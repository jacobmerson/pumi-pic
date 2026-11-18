#include "../test/particle_backend.hpp"
#include "../test/search_member_readback.hpp"
#include <Omega_h_build.hpp>
#include <Omega_h_mesh.hpp>
#include <pumipic_adjacency.hpp>
#include <team_policy.hpp>
#include <array>
#include <cstdio>
#include <cmath>
#include <algorithm>
#include <memory>
#include <string>
namespace o = Omega_h;
namespace p = pumipic;
using Particle = pumipic::SearchMembers<p::MemberTypes<p::Vector3d,p::Vector3d,int>>;
using PS = p::ParticleStructure<Particle>;

// Black-box compatibility probe: compile unchanged against each revision.
// Sentinels expose whether an API overwrites caller-owned output buffers.
int main(int argc, char** argv) {
  o::Library library(&argc,&argv);
  if (argc < 3 || argc > 5) return 2;
  const int dim = std::stoi(argv[1]);
  const std::string api = argv[2];
  if (api != "legacy" && api != "general" && api != "overload") return 2;
  if (api == "overload" && dim != 3) return 2;
  const bool verify = argc >= 4 && std::string(argv[3]) == "--verify";
  const std::string structure=argc==5?argv[4]:"dps";
  if(!p::testing::valid_backend(structure))return 2;
  bool valid = true;
  if (dim != 2 && dim != 3) return 2;
  OMEGA_H_CHECK(library.world()->size() == 1);
  auto mesh = o::build_box(library.self(), OMEGA_H_SIMPLEX, 1,1,dim == 3 ? 1 : 0,
                          1,1,dim == 3 ? 1 : 0);
  const o::HostRead<o::LO> vertices(mesh.ask_elem_verts());
  const o::HostRead<o::Real> coordinates(mesh.coords());
  const o::HostRead<o::LO> sides(mesh.ask_down(dim,dim-1).ab2b);
  const o::HostRead<o::LO> side_vertices(mesh.ask_verts_of(dim-1));
  const auto upward = mesh.ask_up(dim-1,dim);
  const o::HostRead<o::LO> offsets(upward.a2ab);
  const o::HostRead<o::LO> adjacent(upward.ab2b);
  int internal_neighbor = -1;
  o::Vector<3> center{0,0,0}, vertex{0,0,0}, edge{0,0,0};
  for (int v = 0; v <= dim; ++v)
    for (int d = 0; d < dim; ++d)
      center[d] += coordinates[dim*vertices[v]+d] / (dim+1);
  for (int d = 0; d < dim; ++d) {
    vertex[d] = coordinates[dim*vertices[0]+d];
    edge[d] = 0.5 * (vertex[d] + coordinates[dim*vertices[1]+d]);
  }
  o::Vector<3> internal{0,0,0}, boundary{0,0,0};
  bool have_internal = false, have_boundary = false;
  for (int local = 0; local <= dim; ++local) {
    const int side = sides[local];
    const bool exposed = offsets[side+1] - offsets[side] == 1;
    auto& point = exposed ? boundary : internal;
    if ((exposed && have_boundary) || (!exposed && have_internal)) continue;
    for (int v = 0; v < dim; ++v)
      for (int d = 0; d < dim; ++d)
        point[d] += coordinates[dim*side_vertices[dim*side+v]+d] / dim;
    if (exposed) have_boundary = true;
    else {
      have_internal = true;
      const int a = adjacent[offsets[side]], b = adjacent[offsets[side]+1];
      internal_neighbor = a == 0 ? b : a;
    }
  }
  OMEGA_H_CHECK(have_internal && have_boundary);
  const std::array<o::Vector<3>,8> targets{{
      0.9*center+0.1*vertex, center, internal,
      internal+0.25*(internal-center), boundary+0.25*(boundary-center),
      vertex, edge, center+o::Vector<3>{1.5,0.2,dim == 3 ? 0.3 : 0}}};
  const std::array<const char*,8> names{{"interior","stationary","internal_face",
      "cross_face","exit_boundary","vertex","edge","long_exit"}};
  PS::kkLidView ppe("particles_per_element",mesh.nelems());
  PS::kkGidView gids("element_ids",mesh.nelems());
  o::parallel_for(mesh.nelems(),OMEGA_H_LAMBDA(int e){ppe(e)=e==0;gids(e)=e;});
  auto policy=p::TeamPolicyAuto(mesh.nelems(),1);
  auto particles=p::testing::make_particles<Particle>(structure,policy,mesh.nelems(),1,ppe,gids);
  auto origin=particles->get<0>(); auto destination=particles->get<1>(); auto ids=particles->get<2>();
  o::Write<o::LO> active_slot(1,-1);
  for(int sample=0;sample<8;++sample) {
    if(argc==4 && !verify && std::string(argv[3])!=names[sample]) continue;
    const auto target=targets[sample];
    auto initialize=PS_LAMBDA(int,int pid,bool mask){
      if(!mask)return;
      active_slot[0]=pid;ids(pid)=pid;
      for(int d=0;d<3;++d){origin(pid,d)=center[d];destination(pid,d)=target[d];}
    };
    p::parallel_for(particles.get(),initialize,"initialize_contract_probe");
    const int slot=o::HostRead<o::LO>(active_slot)[0];
    for(int supplied=0;supplied<2;++supplied) {
      p::SearchInteger<Particle> elements,faces;
      p::SearchPoint<Particle> points;
      if(supplied)elements=initialized_search_member<0>(particles.get(),0);
      if(supplied || (api!="general" && dim==3)) {
        faces=initialized_search_member<2>(particles.get(),-99);
        points=initialized_search_member<5>(particles.get(),-777.0);
      }
      bool found;
      if(api=="general")
        found=p::search_mesh(mesh,particles.get(),origin,destination,ids,elements,true,faces,points,20,0);
      else if(api=="overload")
        found=p::search_mesh<Particle,decltype(origin),decltype(ids)>(mesh,particles.get(),origin,destination,ids,elements,points,faces,20,0);
      else if(dim==2) {
        if(!supplied)elements=initialized_search_member<0>(particles.get(),-1);
        found=p::search_mesh_2d(mesh,particles.get(),origin,destination,ids,elements,20,false);
      } else
        found=p::search_mesh_3d(mesh,particles.get(),origin,destination,ids,elements,points,faces,20,0);
      const int parent=search_field_host(elements)[slot];
      int face=-999;
      std::array<double,3> point{{-777,-777,-777}};
      if(faces.size())face=search_field_host(faces)[slot];
      if(points.size()) {
        const auto host=search_field_host(points,dim);
        for(int d=0;d<dim;++d)point[d]=host[dim*slot+d];
      }
      bool contains=false;
      if(parent>=0) {
        if(dim==2) {
          o::Matrix<2,3> cell;
          for(int v=0;v<3;++v)for(int d=0;d<2;++d)cell[v][d]=coordinates[2*vertices[3*parent+v]+d];
          contains=p::all_positive(o::barycentric_from_global<2,2>(o::Vector<2>{target[0],target[1]},cell),1e-8);
        } else {
          o::Matrix<3,4> cell;
          for(int v=0;v<4;++v)for(int d=0;d<3;++d)cell[v][d]=coordinates[3*vertices[4*parent+v]+d];
          contains=p::all_positive(o::barycentric_from_global<3,3>(target,cell),1e-8);
        }
      }
      if (verify && api != "general") {
        const int expected = sample == 3 ? internal_neighbor :
            ((sample == 4 || sample == 7) ? -1 : 0);
        bool matches = found && parent == expected;
        if (dim == 3 && expected >= 0) {
          matches &= face == -99;
          for (int d = 0; d < 3; ++d) matches &= point[d] == -777;
        } else if (dim == 3) {
          matches &= face >= 0;
          if (face >= 0) matches &= offsets[face+1]-offsets[face] == 1;
          // The unit-box exit is an independent reference for boundary hits.
          double fraction = 1;
          for (int d = 0; d < dim; ++d) {
            const double displacement = target[d]-center[d];
            if (target[d] < 0) fraction = std::min(fraction,-center[d]/displacement);
            if (target[d] > 1) fraction = std::min(fraction,(1-center[d])/displacement);
          }
          for (int d = 0; d < dim; ++d)
            matches &= std::fabs(point[d]-(center[d]+fraction*(target[d]-center[d]))) < 1e-12;
        }
        if (!matches) {
          std::fprintf(stderr,"Legacy contract mismatch: dim=%d api=%s case=%s supplied=%d expected_parent=%d actual_parent=%d face=%d\n",
              dim,api.c_str(),names[sample],supplied,expected,parent,face);
          valid = false;
        }
      }
      std::printf("CONTRACT_RESULT {\"dim\":%d,\"api\":\"%s\",\"case\":\"%s\",\"supplied\":%d,\"found\":%d,\"parent\":%d,\"contains\":%d,\"face\":%d,\"points_size\":%d,\"faces_size\":%d,\"point\":[%.17g,%.17g,%.17g]}\n",
          dim,api.c_str(),names[sample],supplied,found,parent,contains,face,int(dim*points.size()),int(faces.size()),point[0],point[1],point[2]);
      std::fflush(stdout);
    }
  }
  return valid ? 0 : 1;
}
