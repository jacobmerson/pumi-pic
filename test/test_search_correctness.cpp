#include "particle_backend.hpp"
#include "search_reference.hpp"
#include <ppAssert.h>
#include "search_member_readback.hpp"
#include <Omega_h_build.hpp>
#include <pumipic_adjacency.hpp>
#include <team_policy.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace o = Omega_h;
namespace p = pumipic;
using Particle = pumipic::SearchMembers<p::MemberTypes<p::Vector3d,p::Vector3d,int>>;
using PS = p::ParticleStructure<Particle>;
constexpr unsigned long long seed = 0x5ea2c2026ULL;

struct Transform {
  const char* name;
  double scale,offset,aspect,shear;
  Point operator()(Point x,int dim) const {
    Point y{};
    y[0]=offset+scale*(x[0]+shear*x[1]);
    y[1]=offset+scale*(dim==2 ? aspect : 1)*x[1];
    if (dim==3) y[2]=offset+scale*aspect*x[2];
    return y;
  }
};

struct DelegatedRemoval {
  template <typename Origin,typename Target>
  void operator()(o::Mesh& mesh,PS* particles,p::SearchInteger<Particle>& elements,
      p::SearchInteger<Particle>& next,p::SearchInteger<Particle>& faces,p::SearchInteger<Particle>& exits,
      p::SearchPoint<Particle>& points,p::SearchInteger<Particle>& done,Origin origin,Target target) const {
    p::RemoveParticleOnGeometricModelExit<Particle,Origin> remove(mesh,true);
    remove(mesh,particles,elements,next,faces,exits,points,done,origin,target);
  }
};

struct Result {
  bool found;
  std::vector<int> elements,faces,done;
  std::vector<double> points;
};

template <typename Policy>
Result trace(o::Mesh& mesh,PS* particles,Policy& policy,o::Reals areas,o::Reals maps) {
  p::SearchInteger<Particle> elements,next,faces,exits,done;
  p::SearchPoint<Particle> points;
  const bool found=p::trace_particle_through_mesh(mesh,particles,particles->get<0>(),
      particles->get<1>(),particles->get<2>(),elements,next,true,faces,points,exits,
      50,false,policy,areas,done,1e-8
#ifdef PUMIPIC_HAS_SEARCH_MAPS
      ,maps
#endif
      );
  const auto he=search_field_host(elements),hf=search_field_host(faces),hd=search_field_host(done);
  const auto hp=search_field_host(points,mesh.dim());
  Result result{found,{},{},{},{}};
  for (int i=0;i<elements.size();++i) {
    result.elements.push_back(he[i]); result.faces.push_back(hf[i]); result.done.push_back(hd[i]);
  }
  for (int i=0;i<mesh.dim()*points.size();++i) result.points.push_back(hp[i]);
  return result;
}

int run(o::Library& library,int dim,bool stress,const std::string& structure) {
  std::vector<Transform> transforms = stress ? std::vector<Transform>{
      {"small",1e-4,0,1,0}, {"large",1e4,0,1,0},
      {"far",0.01,1e9,1,0.3}, {"sliver",1,0,1e-5,0.3},
      {"ill-conditioned",1,0,1e-7,0.3}} : std::vector<Transform>{
      {"unit",1,0,1,0}, {"translated",2,1000,1,0}, {"sheared",1,0,1,0.7}};
  if (!stress && dim==2) transforms.push_back({"nonconvex",1,0,1,0});
  int failures=0;
  for (const auto& transform:transforms) {
    const bool nonconvex=std::string(transform.name)=="nonconvex";
    o::Mesh box(&library);box.set_comm(library.self());
    if (nonconvex)
      o::build_from_elems_and_coords(&box,OMEGA_H_SIMPLEX,2,
          o::LOs{0,1,4,0,4,3,1,2,5,1,5,4,3,4,7,3,7,6},
          o::Reals{0,0,1,0,2,0,0,1,1,1,2,1,0,2,1,2});
    else box=o::build_box(library.self(),OMEGA_H_SIMPLEX,1,1,dim==3?1:0,2,2,dim==3?2:0);
    const o::HostRead<o::Real> box_coords(box.coords());
    o::HostWrite<o::Real> transformed(dim*box.nverts());
    for (int v=0;v<box.nverts();++v) {
      Point point{};
      for (int d=0;d<dim;++d) point[d]=box_coords[dim*v+d];
      point=transform(point,dim);
      for (int d=0;d<dim;++d) transformed[dim*v+d]=point[d];
    }
    o::Mesh mesh(&library);mesh.set_comm(library.self());
    o::build_from_elems_and_coords(&mesh,OMEGA_H_SIMPLEX,dim,box.ask_elem_verts(),
        o::Reals(o::Write<o::Real>(transformed)));
    const o::HostRead<o::LO> vertices(mesh.ask_elem_verts());
    const o::HostRead<o::Real> coords(mesh.coords());
    std::vector<Cell> cells(mesh.nelems());
    for (int e=0;e<mesh.nelems();++e) for (int v=0;v<=dim;++v)
      for (int d=0;d<dim;++d) cells[e][v][d]=coords[dim*vertices[(dim+1)*e+v]+d];
    constexpr int per_element=32;
    const int count=per_element*mesh.nelems();
    o::HostWrite<o::Real> origins(3*count),targets(3*count);
    std::vector<Point> host_origins(count),host_targets(count);
    std::mt19937_64 random(seed);
    std::uniform_real_distribution<double> uniform(0,1);
    for (int i=0;i<count;++i) {
      const int e=i/per_element;
      double weights[4]{},sum=0;
      for (int v=0;v<=dim;++v) { weights[v]=0.2+uniform(random);sum+=weights[v]; }
      for (int v=0;v<=dim;++v) for (int d=0;d<dim;++d)
        host_origins[i][d]+=weights[v]/sum*cells[e][v][d];
      Point destination{};
      for (int d=0;d<dim;++d) destination[d]=-0.25+(nonconvex?2.5:1.5)*uniform(random);
      host_targets[i]=transform(destination,dim);
      if (i%8==0) host_targets[i]=host_origins[i];
      if (i%8==1) for (int d=0;d<dim;++d)
        host_targets[i][d]=0.99*host_origins[i][d]+0.01*cells[e][0][d];
      // Include paths whose endpoints are inside the L but which can leave and
      // re-enter it. Endpoint containment alone must not accept such a path.
      if (nonconvex && i%8==2) {
        if (host_origins[i][1]>1) host_targets[i]=Point{{1.8,0.6,0}};
        else if (host_origins[i][0]>1) host_targets[i]=Point{{0.4,1.8,0}};
      }
      for (int d=0;d<3;++d) {
        origins[3*i+d]=host_origins[i][d];targets[3*i+d]=host_targets[i][d];
      }
    }
    const o::Reals device_origins=o::Write<o::Real>(origins),device_targets=o::Write<o::Real>(targets);
    PS::kkLidView ppe("particles_per_element",mesh.nelems());
    PS::kkGidView gids("element_ids",mesh.nelems());
    o::parallel_for(mesh.nelems(),OMEGA_H_LAMBDA(int e){ppe(e)=per_element;gids(e)=e;});
    auto team=p::TeamPolicyAuto(mesh.nelems(),1);
    auto particles=p::testing::make_particles<Particle>(structure,team,mesh.nelems(),count,ppe,gids);
    auto origin=particles->get<0>();auto target=particles->get<1>();auto ids=particles->get<2>();
    // Assign host corpus IDs independently of padding/order in the particle structure.
    o::Write<o::LO> offsets(mesh.nelems(),0);
    auto initialize=PS_LAMBDA(int e,int pid,bool mask) {
      if (!mask) return;
      const int i=per_element*e+Kokkos::atomic_fetch_add(&offsets[e],1);
      ids(pid)=i;
      for (int d=0;d<3;++d) { origin(pid,d)=device_origins[3*i+d];target(pid,d)=device_targets[3*i+d]; }
    };
    p::parallel_for(particles.get(),initialize,"initialize_oracle_corpus");
    o::Write<o::LO> slot_to_case(particles->capacity(),-1);
    auto identify=PS_LAMBDA(int,int pid,bool mask){if(mask)slot_to_case[pid]=ids(pid);};
    p::parallel_for(particles.get(),identify,"identify_oracle_corpus");
    const o::HostRead<o::LO> cases(slot_to_case);
    auto areas=measure_elements_real(&mesh);
#ifdef PUMIPIC_HAS_SEARCH_MAPS
    auto maps=p::compute_search_maps(mesh);
#else
    const o::Reals maps;
#endif
    // Nonempty zero maps force every cached query to fall back, without adding
    // a production switch or changing the original numerical predicates.
    const o::Reals no_fast_path=o::Write<o::Real>(maps.size(),0.0);
    p::RemoveParticleOnGeometricModelExit<Particle,decltype(origin)> native(mesh,true);
    DelegatedRemoval delegated;
    const std::array<Result,4> results{{trace(mesh,particles.get(),delegated,areas,no_fast_path),
        trace(mesh,particles.get(),native,areas,no_fast_path),
        trace(mesh,particles.get(),delegated,areas,maps),trace(mesh,particles.get(),native,areas,maps)}};
    for (int mode=0;mode<4;++mode) if (!results[mode].found) {
      std::fprintf(stderr,"ORACLE_INCOMPLETE dim=%d transform=%s mode=%d\n",dim,transform.name,mode);
      ++failures;
    }
    const auto up=mesh.ask_up(dim-1,dim);
    const o::HostRead<o::LO> face_offsets(up.a2ab);
    const o::HostRead<o::LO> face_elements(up.ab2b);
    const o::HostRead<o::LO> face_vertices(mesh.ask_verts_of(dim-1));
    int oracle_errors[4]{},regressions=0,differences=0,reentries=0;
    for (int pid=0;pid<particles->capacity();++pid) {
      const int i=cases[pid];if(i<0)continue;
      const auto exit=first_exit(cells,host_origins[i],host_targets[i],dim);
      if (nonconvex && exit<1-1e-11L) {
        bool target_inside=false;
        for (const auto& cell:cells) target_inside |= contains(cell,host_targets[i],dim);
        reentries += target_inside;
      }
      bool baseline_correct=false;
      for (int mode=0;mode<4;++mode) {
        const auto& result=results[mode];
        const int parent=result.elements[pid];
        bool correct=result.done[pid];
        if (exit>=1-1e-11L) correct &= parent>=0 && parent<mesh.nelems() && contains(cells[parent],host_targets[i],dim);
        else {
          const int face=result.faces[pid];
          correct &= parent==-1 && face>=0 && face<mesh.nents(dim-1);
          if (face>=0 && face<mesh.nents(dim-1)) {
            const bool exposed=face_offsets[face+1]-face_offsets[face]==1;
            correct &= exposed;
            if (exposed) {
              const int owner=face_elements[face_offsets[face]];
              const auto a=coordinates(cells[owner],host_origins[i],dim);
              const auto b=coordinates(cells[owner],host_targets[i],dim);
              for (int v=0;v<=dim;++v) {
                bool on_face=false;
                for (int j=0;j<dim;++j)
                  on_face |= vertices[(dim+1)*owner+v]==face_vertices[dim*face+j];
                const auto crossing=a[v]+exit*(b[v]-a[v]);
                correct &= on_face ? crossing>=-1e-9L : std::fabs(crossing)<=1e-9L;
              }
            }
          }
          for (int d=0;d<dim;++d) {
            const auto expected=host_origins[i][d]+exit*(host_targets[i][d]-host_origins[i][d]);
            // Coordinate tolerance only accounts for double representation and
            // the existing intersection tolerance, not a different containing cell.
            const auto tolerance=2e-7*transform.scale+8e-16*std::abs(transform.offset);
            correct &= std::fabs(result.points[dim*pid+d]-expected)<=tolerance;
          }
        }
        if (mode==0) baseline_correct=correct;
        if (!correct) {
          ++oracle_errors[mode];
          if (mode==3 && baseline_correct) ++regressions;
          if (failures<8) std::fprintf(stderr,"ORACLE_ERROR seed=%llu dim=%d transform=%s case=%d mode=%d parent=%d expected_exit=%.18Lg origin=(%.17g,%.17g,%.17g) target=(%.17g,%.17g,%.17g)\n",
              seed,dim,transform.name,i,mode,parent,exit,host_origins[i][0],host_origins[i][1],host_origins[i][2],host_targets[i][0],host_targets[i][1],host_targets[i][2]);
          ++failures;
        }
      }
      if (results[0].elements[pid]!=results[3].elements[pid] || results[0].faces[pid]!=results[3].faces[pid]) ++differences;
    }
    if (nonconvex && !reentries) { std::fprintf(stderr,"Nonconvex corpus missed re-entry\n");++failures; }
    std::printf("ORACLE_RESULT dim=%d transform=%s cases=%d errors_reference=%d errors_fused_only=%d errors_cache_only=%d errors_optimized=%d regressions=%d state_differences=%d reentries=%d\n",
        dim,transform.name,count,oracle_errors[0],oracle_errors[1],oracle_errors[2],oracle_errors[3],regressions,differences,reentries);
  }
  return failures?1:0;
}

int main(int argc,char** argv) {
  o::Library library(&argc,&argv);
  if(argc<2||argc>4)return 2;
  const int dim=std::stoi(argv[1]);
  if (dim!=2 && dim!=3) return 2;
  bool stress=false;std::string structure="dps";
  for(int a=2;a<argc;++a){if(std::string(argv[a])=="--stress")stress=true;else structure=argv[a];}
  if(!p::testing::valid_backend(structure))return 2;
  return run(library,dim,stress,structure);
}
