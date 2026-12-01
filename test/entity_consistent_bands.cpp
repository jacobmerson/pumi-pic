#include <pumipic_entity_precomputed.hpp>
#include <Omega_h_build.hpp>
#include <cstdio>

namespace o=Omega_h;
namespace n=pumipic::entity_native;

struct ObservePiece {
  o::Write<double> length;
  o::Write<int> events,region;
  OMEGA_H_DEVICE n::Action operator()(int pid,const n::Event<3>& event,
      o::Vector<3>&)const {
    length[pid]+=event.length;
    ++events[pid];region[pid]=event.region;
    return n::Action::proceed;
  }
};

// Execute the reproductions in the configured execution space, including CUDA.
// Completion, true length, and attribution are checked separately.
int near_face(o::CommPtr comm) {
  auto mesh=o::build_box(comm,OMEGA_H_SIMPLEX,1,1,1,1,1,1);
  const auto cache=n::precomputed::prepare(mesh);PS_ALWAYS_ASSERT(cache.valid);
  const n::PrecomputedGeometry g(mesh,cache);
  const auto up=mesh.ask_up(2,3);const auto fv=mesh.ask_verts_of(2);
  const auto xyz=mesh.coords();const int count=mesh.nents(2);
  o::Write<double> length(count,0.);
  o::Write<int> events(count,0),region(count,-1),bad(count,0),tested(count,0);
  const ObservePiece observe{length,events,region};
  o::parallel_for(count,OMEGA_H_LAMBDA(int face){
    if(up.a2ab[face+1]-up.a2ab[face]!=2)return;
    const int first=up.ab2b[up.a2ab[face]],second=up.ab2b[up.a2ab[face]+1];
    const bool first_is_lower=g.entities.global_ids[3][first]<g.entities.global_ids[3][second];
    const int lower=first_is_lower?first:second,other=first_is_lower?second:first;
    int sign=0;for(int v=0;v<4;++v)if(g.face(lower,v)==face)sign=g.inward_sign(lower,v);
    o::Vector<3> center=o::zero_vector<3>(),normal;
    for(int d=0;d<3;++d){
      for(int v=0;v<3;++v)center[d]+=xyz[3*fv[3*face+v]+d]/3.;
      normal[d]=g.planes[8*face+3+d];
    }
    const double error=g.planes[8*face+6];
    n::State<3> state;state.origin=center-.75*error*sign*normal;
    state.destination=center-1.5*error*sign*normal;state.location={face,2};
    const double expected=o::norm(state.destination-state.origin);
    n::walk(g,state,face,observe,100);
    tested[face]=1;
    bad[face]=state.status!=n::Status::complete||state.parameter!=1||
      state.location.dim!=2||state.location.id!=face||events[face]!=1||
      region[face]!=other||!(expected>0)||
      Kokkos::abs(length[face]-expected)>1e-12*expected;
  },"consistent_band_nearface");
  const o::HostRead<int> failures(bad),cases(tested);
  int failed=0,total=0;for(int f=0;f<count;++f){failed+=failures[f];total+=cases[f];}
  PS_ALWAYS_ASSERT(total==6);
  std::printf("CONSISTENT_NEARFACE cases=%d failures=%d\n",total,failed);
  return failed;
}

int tangent(o::CommPtr comm,double shift,double alpha) {
  auto mesh=o::build_box(comm,OMEGA_H_SIMPLEX,1,1,1,1,1,1);
  const auto old=mesh.coords();o::Write<double> moved(old.size());
  o::parallel_for(old.size(),OMEGA_H_LAMBDA(int i){moved[i]=old[i]+shift;});
  mesh.set_coords(moved);
  const auto cache=n::precomputed::prepare(mesh,0,alpha);PS_ALWAYS_ASSERT(cache.valid);
  const n::PrecomputedGeometry g(mesh,cache);
  const o::HostRead<double> xyz(mesh.coords());const o::HostRead<int> fv(mesh.ask_verts_of(2));
  int face=-1;
  for(int f=0;f<mesh.nents(2);++f){
    bool match=true;for(int v=0;v<3;++v)match&=xyz[3*fv[3*f+v]+2]==shift+1;
    if(match){face=f;break;}
  }
  PS_ALWAYS_ASSERT(face>=0);
  o::Vector<3> origin=o::zero_vector<3>();
  for(int d=0;d<3;++d)for(int v=0;v<3;++v)origin[d]+=xyz[3*fv[3*face+v]+d]/3.;
  origin[2]=shift+1;auto destination=origin;destination[0]+=.03125;
  o::Write<double> length(1,0.);o::Write<int> events(1,0),region(1,-1),bad(1,0);
  const ObservePiece observe{length,events,region};
  o::parallel_for(1,OMEGA_H_LAMBDA(int){
    n::State<3> state;state.origin=origin;state.destination=destination;state.location={face,2};
    n::walk(g,state,0,observe,100);
    bad[0]=state.status!=n::Status::complete||state.parameter!=1||events[0]!=1||
      Kokkos::abs(length[0]-.03125)>1e-14||region[0]<0;
  },"consistent_band_tangent");
  const int failed=o::HostRead<int>(bad)[0];
  std::printf("CONSISTENT_TANGENCY shift=%.9g alpha=%.9g failures=%d\n",shift,alpha,failed);
  return failed;
}

int main(int argc,char** argv) {
  o::Library lib(&argc,&argv);int failures=near_face(lib.self());
  for(double shift:{0.,1e3,1e5,1e6,1e7,1e8})
    for(double alpha:{1e-8,1e-4})failures+=tangent(lib.self(),shift,alpha);
  return failures?1:0;
}
