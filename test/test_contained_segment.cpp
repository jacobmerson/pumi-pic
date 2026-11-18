#include <ppAssert.h>
#include "search_member_readback.hpp"
#include <Omega_h_file.hpp>
#include <Omega_h_mesh.hpp>
#include <pumipic_adjacency.hpp>
#include <team_policy.hpp>
#include <climits>
#include <cstdio>
#include <memory>
namespace o = Omega_h;
namespace p = pumipic;
using Particle = pumipic::SearchMembers<p::MemberTypes<p::Vector3d,p::Vector3d,int,p::Vector3d>>;
using PS = p::ParticleStructure<Particle>;
int main(int argc,char** argv) {
  o::Library library(&argc,&argv);
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s <cube/7k.osh>\n", argv[0]);
    return 2;
  }
  auto mesh=o::read_mesh_file(argv[1],library.world());
  PS_ALWAYS_ASSERT(mesh.dim() == 3 && library.world()->size() == 1);
  // Upstream 6dfdde2 incorrectly follows the infinite ray to element 5178,
  // then deletes this particle on the next movement. Fuad's 3c8f405 retains it.
  // Both segments are strict convex combinations of the centroid and a vertex,
  // so the correct parent is unambiguously 2303 throughout.
  const int initial=2303;
  PS_ALWAYS_ASSERT(mesh.nelems() > initial);
  auto vertices=mesh.ask_elem_verts();
  auto coordinates=mesh.coords();
  PS::kkLidView ppe("ppe",mesh.nelems());
  PS::kkGidView gids("gids",mesh.nelems());
  o::parallel_for(mesh.nelems(),OMEGA_H_LAMBDA(int e) {
    ppe(e)= e==initial ? 1 : 0; gids(e)=e;
  });
  auto policy=p::TeamPolicyAuto(10000,32);
  std::unique_ptr<PS> particles(new p::SellCSigma<Particle>(policy,INT_MAX,1024,mesh.nelems(),1,ppe,gids));
  auto origin=particles->get<0>(); auto target=particles->get<1>(); auto ids=particles->get<2>();
  o::Write<o::LO> slot(1,-1);
  auto init=PS_LAMBDA(int,int pid,bool mask) {
    if(!mask) return;
    slot[0]=pid; ids(pid)=0;
    for(int d=0;d<3;++d) {
      double center=0;
      for(int v=0;v<4;++v) center+=coordinates[3*vertices[4*initial+v]+d]/4;
      origin(pid,d)=center;
      target(pid,d)=0.9*center+0.1*coordinates[3*vertices[4*initial]+d];
    }
  };
  p::parallel_for(particles.get(),init,"init_contained_segment");
  p::SearchInteger<Particle> elements,faces;
  p::SearchPoint<Particle> points;
  const bool found=p::search_mesh(mesh,particles.get(),origin,target,ids,elements,true,faces,points,200,0);
  const int parent=search_field_host(elements)[o::HostRead<o::LO>(slot)[0]];
  std::printf("CONTAINED SEGMENT expected_parent=%d actual_parent=%d found=%d\n",initial,parent,found);
  auto continue_motion=PS_LAMBDA(int,int pid,bool mask) {
    if(!mask) return;
    for(int d=0;d<3;++d) {
      origin(pid,d)=target(pid,d);
      target(pid,d)=0.9*target(pid,d)+0.1*coordinates[3*vertices[4*initial]+d];
    }
  };
  p::parallel_for(particles.get(),continue_motion,"continue_contained_segment");
  const bool second=p::search_mesh(mesh,particles.get(),origin,target,ids,elements,true,faces,points,200,0);
  const int second_parent=search_field_host(elements)[o::HostRead<o::LO>(slot)[0]];
  std::printf("SECOND CONTAINED SEGMENT expected_parent=%d actual_parent=%d found=%d\n",initial,second_parent,second);
  return found && parent==initial && second && second_parent==initial ? 0 : 1;
}
