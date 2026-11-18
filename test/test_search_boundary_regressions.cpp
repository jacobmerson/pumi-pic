#include <ppAssert.h>
#include "search_member_readback.hpp"
#include <Omega_h_build.hpp>
#include <Omega_h_mesh.hpp>
#include <pumipic_adjacency.hpp>
#include <team_policy.hpp>
#include <cstdio>
#include <memory>
#include <string>

namespace o = Omega_h;
namespace p = pumipic;
using Particle = pumipic::SearchMembers<p::MemberTypes<p::Vector3d, p::Vector3d, int>>;
using PS = p::ParticleStructure<Particle>;

int main(int argc, char** argv) {
  o::Library library(&argc, &argv);
  if (argc != 2) return 2;
  const std::string scenario = argv[1];
  if (scenario != "shared-face" && scenario != "edge-exit") return 2;
  PS_ALWAYS_ASSERT(library.world()->size() == 1);
  o::Mesh mesh(&library);
  mesh.set_comm(library.self());
  // Two positively oriented tetrahedra sharing the z=0 face.
  o::build_from_elems_and_coords(&mesh, OMEGA_H_SIMPLEX, 3,
      o::LOs{0,1,2,3, 0,2,1,4},
      o::Reals{0,0,0, 1,0,0, 0,1,0, 0,0,1, 0,0,-1});
  PS::kkLidView ppe("particles_per_element", 2);
  PS::kkGidView gids("element_ids", 2);
  o::parallel_for(2, OMEGA_H_LAMBDA(int e) { ppe(e) = e == 0; gids(e) = e; });
  auto policy = p::TeamPolicyAuto(2, 1);
  std::unique_ptr<PS> particles(new p::DPS<Particle>(policy, 2, 1, ppe, gids));
  auto origin = particles->get<0>();
  auto target = particles->get<1>();
  auto ids = particles->get<2>();
  o::Write<o::LO> slot(1, -1);
  const auto vertices = mesh.ask_elem_verts();
  const auto coordinates = mesh.coords();
  bool passed = true;
  for (int sample = 0; sample < 2; ++sample) {
    // Shared-face origins have a small negative coordinate in their recorded
    // parent. Test continuing into the neighbor and returning into the parent.
    const double destination_z = sample == 0 ? -0.2 : 0.2;
    const double perturbation = sample == 0 ? -1e-9 : 1e-9;
    const bool shared = scenario == "shared-face";
    auto initialize = PS_LAMBDA(int, int pid, bool mask) {
      if (!mask) return;
      slot[0] = pid;
      ids(pid) = pid;
      origin(pid,0) = origin(pid,1) = 0.25;
      origin(pid,2) = shared ? -2e-8 : 0.25;
      target(pid,0) = target(pid,1) = shared ? 0.25 : 0.75 + perturbation;
      target(pid,2) = shared ? destination_z : -0.25;
    };
    p::parallel_for(particles.get(), initialize, "initialize_boundary_regression");
    const int active = o::HostRead<o::LO>(slot)[0];
    p::SearchInteger<Particle> elements, faces;
    p::SearchPoint<Particle> points;
    if (shared) {
      const bool found = p::search_mesh(mesh, particles.get(), origin, target, ids,
                                        elements, true, faces, points, 20);
      const int actual = search_field_host(elements)[active];
      const int expected = sample == 0 ? 1 : 0;
      std::printf("SHARED_FACE case=%d expected_parent=%d actual_parent=%d found=%d\n",
                  sample, expected, actual, found);
      passed = found && actual == expected && passed;
    } else {
      // Independent affine clipping computes the first zero of the tetrahedral
      // barycentric coordinates, then identifies its opposite face by vertices.
      const o::HostRead<o::LO> hv(vertices);
      const o::HostRead<o::Real> hc(coordinates);
      o::Matrix<3,4> tet;
      for (int v = 0; v < 4; ++v)
        for (int d = 0; d < 3; ++d) tet[v][d] = hc[3*hv[v]+d];
      const auto a = o::barycentric_from_global<3,3>(o::Vector<3>{0.25,0.25,0.25}, tet);
      const auto b = o::barycentric_from_global<3,3>(
          o::Vector<3>{0.75+perturbation,0.75+perturbation,-0.25}, tet);
      double first = 2;
      int opposite = -1;
      for (int v = 0; v < 4; ++v) {
        if (b[v] >= a[v]) continue;
        const double crossing = a[v] / (a[v] - b[v]);
        if (crossing < first) { first = crossing; opposite = hv[v]; }
      }
      PS_ALWAYS_ASSERT(opposite >= 0 && first > 0 && first < 1);
      const o::HostRead<o::LO> sides(mesh.ask_down(3,2).ab2b);
      const o::HostRead<o::LO> face_vertices(mesh.ask_verts_of(2));
      int expected = -1;
      for (int f = 0; f < 4; ++f) {
        const int face = sides[f];
        bool contains_opposite = false;
        for (int v = 0; v < 3; ++v)
          contains_opposite |= face_vertices[3*face+v] == opposite;
        if (!contains_opposite) expected = face;
      }
      elements = initialized_search_member<0>(particles.get(),0);
      auto done=initialized_search_member<4>(particles.get(),0);
      auto exit=initialized_search_member<3>(particles.get(),-1);
      points = initialized_search_member<5>(particles.get(),0);
      p::find_exit_face(mesh, particles.get(), origin, target, elements, done,
                        exit, points, 1e-8);
      const int actual=search_field_host(exit)[active];
      std::printf("EDGE_EXIT case=%d expected_face=%d actual_face=%d parameter=%.17g\n",
                  sample, expected, actual, first);
      passed = actual == expected && passed;
    }
  }
  return passed ? 0 : 1;
}
