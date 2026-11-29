#include <pumipic_entity_precomputed.hpp>
#include <Omega_h_build.hpp>
#include <cstdio>
#include <string>
namespace o=Omega_h;namespace n=pumipic::entity_native;
struct Proceed {KOKKOS_INLINE_FUNCTION n::Action operator()(int,const n::Event<3>&,o::Vector<3>&)const{return n::Action::proceed;}};
int main(int argc,char**argv){const bool strict=argc>1&&std::string(argv[1])=="--require-completion";int unsupported=0;o::Library lib(&argc,&argv);for(double shift:{0.,1e3,1e5,1e6,1e7,1e8})for(double alpha:{1e-8,1e-4}){
 auto mesh=o::build_box(lib.self(),OMEGA_H_SIMPLEX,1,1,1,1,1,1);const auto old=mesh.coords();o::Write<double> moved(old.size());o::parallel_for(old.size(),OMEGA_H_LAMBDA(int i){moved[i]=old[i]+shift;});mesh.set_coords(moved);
 auto cache=n::precomputed::prepare(mesh,0,alpha);if(!cache.valid){std::printf("TANGENCY shift=%.17g alpha=%.17g cache=0 stage=%d\n",shift,alpha,cache.failure_stage);continue;}n::PrecomputedGeometry g(mesh,cache);const o::HostRead<double> coords(mesh.coords()),planes(cache.planes),inner(cache.face_inner);const o::HostRead<int> fv(mesh.ask_verts_of(2));int face=-1;
 for(int f=0;f<mesh.nents(2);++f){bool match=true;for(int v=0;v<3;++v)match&=coords[3*fv[3*f+v]+2]==shift+1;if(match){face=f;break;}}
 PS_ALWAYS_ASSERT(face>=0);o::Vector<3> a=o::zero_vector<3>();for(int d=0;d<3;++d)for(int v=0;v<3;++v)a[d]+=coords[3*fv[3*face+v]+d]/3.;a[2]=shift+1;auto b=a;b[0]+=.03125;
 n::State<3> state;state.origin=a;state.destination=b;state.location={face,2};n::walk(g,state,0,Proceed{},100);unsupported+=state.status!=n::Status::complete;
 std::printf("TANGENCY shift=%.17g alpha=%.17g cache=1 face_inner=%.17g plane_error=%.17g gate_ratio=%.17g status=%d parameter=%.17g\n",shift,alpha,inner[face],planes[8*face+6],4*planes[8*face+6]/inner[face],int(state.status),state.parameter);
 }return strict&&unsupported?1:0;}
