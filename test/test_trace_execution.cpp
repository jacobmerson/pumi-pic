#include "particle_backend.hpp"
#include <ppAssert.h>
#include "search_member_readback.hpp"
#include <Omega_h_build.hpp>
#include <Omega_h_mesh.hpp>
#include <pumipic_adjacency.hpp>
#include <team_policy.hpp>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>

namespace o = Omega_h;
namespace p = pumipic;
using Particle = pumipic::SearchMembers<p::MemberTypes<p::Vector3d, p::Vector3d, int>>;
using PS = p::ParticleStructure<Particle>;

// Compare direct and delegated policy execution, including returned intermediate
// state at loop limits. This also guards experimental fused execution paths.
struct DelegatingRemoval {
  template <typename Origin, typename Target>
  void operator()(o::Mesh& mesh, PS* particles, p::SearchInteger<Particle>& elements,
      p::SearchInteger<Particle>& next, p::SearchInteger<Particle>& faces, p::SearchInteger<Particle>& exits,
      p::SearchPoint<Particle>& points, p::SearchInteger<Particle>& done,
      Origin origin, Target target) const {
    p::RemoveParticleOnGeometricModelExit<Particle, Origin> policy(mesh, true);
    policy(mesh, particles, elements, next, faces, exits, points, done, origin, target);
  }
};

struct Snapshot {
  bool found;
  int element, next, face, exit, done;
  std::array<double,3> point;
};

template <typename Policy>
Snapshot trace(o::Mesh& mesh, PS* particles, Policy& policy, int slot, int limit,
               o::Reals& areas, const o::Reals& maps) {
  p::SearchInteger<Particle> elements, next, faces, exits, done;
  p::SearchPoint<Particle> points;
  const bool found = p::trace_particle_through_mesh(mesh, particles,
      particles->get<0>(), particles->get<1>(), particles->get<2>(),
      elements, next, true, faces, points, exits, limit, false, policy,
      areas, done, 1e-8
#ifdef PUMIPIC_HAS_SEARCH_MAPS
      , maps
#endif
      );
  Snapshot result{found, search_field_host(elements)[slot],
      search_field_host(next)[slot], search_field_host(faces)[slot],
      search_field_host(exits)[slot], search_field_host(done)[slot], {0,0,0}};
  const auto coordinates=search_field_host(points,mesh.dim());
  for (int d = 0; d < mesh.dim(); ++d) result.point[d] = coordinates[mesh.dim()*slot+d];
  return result;
}

int main(int argc, char** argv) {
  o::Library library(&argc, &argv);
  if(argc<2||argc>3)return 2;
  const std::string structure=argc==3?argv[2]:"dps";
  if(!p::testing::valid_backend(structure))return 2;
  const int dim = std::stoi(argv[1]);
  if (dim != 2 && dim != 3) return 2;
  PS_ALWAYS_ASSERT(library.world()->size() == 1);
  auto mesh = o::build_box(library.self(), OMEGA_H_SIMPLEX, 1,1,dim == 3 ? 1 : 0,
                          1,1,dim == 3 ? 1 : 0);
  const o::HostRead<o::LO> vertices(mesh.ask_elem_verts());
  const o::HostRead<o::Real> coordinates(mesh.coords());
  const o::HostRead<o::LO> sides(mesh.ask_down(dim,dim-1).ab2b);
  const o::HostRead<o::LO> side_vertices(mesh.ask_verts_of(dim-1));
  const auto upward = mesh.ask_up(dim-1,dim);
  const o::HostRead<o::LO> offsets(upward.a2ab);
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
    if (exposed) have_boundary = true; else have_internal = true;
  }
  PS_ALWAYS_ASSERT(have_internal && have_boundary);
  const std::array<o::Vector<3>,8> targets{{
      0.9*center + 0.1*vertex, center, internal,
      internal + 0.25*(internal-center),
      boundary + 0.25*(boundary-center), vertex, edge,
      center + o::Vector<3>{1.5,0.2,dim == 3 ? 0.3 : 0}}};
  PS::kkLidView ppe("particles_per_element", mesh.nelems());
  PS::kkGidView gids("element_ids", mesh.nelems());
  o::parallel_for(mesh.nelems(), OMEGA_H_LAMBDA(int e) { ppe(e) = e == 0; gids(e) = e; });
  auto policy = p::TeamPolicyAuto(mesh.nelems(), 1);
  auto particles=p::testing::make_particles<Particle>(structure,policy,mesh.nelems(),1,ppe,gids);
  auto origin = particles->get<0>(); auto destination = particles->get<1>();
  auto ids = particles->get<2>();
  o::Write<o::LO> active_slot(1,-1);
  auto areas = measure_elements_real(&mesh);
#ifdef PUMIPIC_HAS_SEARCH_MAPS
  const auto maps = p::compute_search_maps(mesh);
#else
  const o::Reals maps;
#endif
  p::RemoveParticleOnGeometricModelExit<Particle,decltype(origin)> native(mesh,true);
  DelegatingRemoval delegated;
  for (int sample = 0; sample < 8; ++sample) {
    const auto target = targets[sample];
    auto initialize = PS_LAMBDA(int, int pid, bool mask) {
      if (!mask) return;
      active_slot[0] = pid; ids(pid) = pid;
      for (int d = 0; d < 3; ++d) { origin(pid,d) = center[d]; destination(pid,d) = target[d]; }
    };
    p::parallel_for(particles.get(),initialize,"initialize_execution_comparison");
    const int slot = o::HostRead<o::LO>(active_slot)[0];
    for (int limit : {0,1,2,20}) {
      const auto a = trace(mesh,particles.get(),native,slot,limit,areas,maps);
      const auto b = trace(mesh,particles.get(),delegated,slot,limit,areas,maps);
      bool same = a.found == b.found && a.element == b.element && a.next == b.next &&
                  a.face == b.face && a.exit == b.exit && a.done == b.done;
      for (int d = 0; d < dim; ++d) same &= std::fabs(a.point[d]-b.point[d]) < 1e-12;
      if (!same) {
        std::fprintf(stderr,"Execution mismatch dim=%d sample=%d limit=%d native=(%d,%d,%d,%d,%d,%d) delegated=(%d,%d,%d,%d,%d,%d)\n",
            dim,sample,limit,a.found,a.element,a.next,a.face,a.exit,a.done,
            b.found,b.element,b.next,b.face,b.exit,b.done);
        return 1;
      }
    }
  }
  return 0;
}
