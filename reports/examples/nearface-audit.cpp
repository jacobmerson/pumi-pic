#include <pumipic_entity_precomputed.hpp>
#include <Omega_h_build.hpp>
#include <cstdio>
#include <string>
namespace o=Omega_h;namespace n=pumipic::entity_native;
struct Proceed {KOKKOS_INLINE_FUNCTION n::Action operator()(int,const n::Event<3>&,o::Vector<3>&)const{return n::Action::proceed;}};
int main(int argc,char**argv){const bool strict=argc>1&&std::string(argv[1])=="--require-completion";int unsupported=0;o::Library lib(&argc,&argv);auto mesh=o::build_box(lib.self(),OMEGA_H_SIMPLEX,1,1,1,1,1,1);auto cache=n::precomputed::prepare(mesh);PS_ALWAYS_ASSERT(cache.valid);n::PrecomputedGeometry g(mesh,cache);const auto up=mesh.ask_up(2,3);const o::HostRead<int> off(up.a2ab),cells(up.ab2b),fv(mesh.ask_verts_of(2)),cv(mesh.ask_elem_verts());const o::HostRead<double> coords(mesh.coords());
for(int f=0;f<mesh.nents(2);++f){if(off[f+1]-off[f]!=2)continue;int carrier=cells[off[f]];if(g.entities.global_ids[3][cells[off[f]+1]]<g.entities.global_ids[3][carrier])carrier=cells[off[f]+1];int sign=0;for(int v=0;v<4;++v)if(g.face(carrier,v)==f)sign=g.inward_sign(carrier,v);o::Vector<3> center=o::zero_vector<3>(),normal;for(int d=0;d<3;++d){for(int v=0;v<3;++v)center[d]+=coords[3*fv[3*f+v]+d]/3.;normal[d]=g.planes[8*f+3+d];}double P=g.planes[8*f+6];auto a=center-.75*P*sign*normal,b=center-1.5*P*sign*normal;auto v=b-a;n::State<3> state;state.origin=a;state.destination=b;state.location={f,2};auto init=n::incident_region<3>(g,state.location,a,v,0);auto A=g.plane_value(f,a,false),B=g.plane_value(f,v,true),T=g.plane_value(f,b,false);n::walk(g,state,0,Proceed{},100);unsupported+=state.status!=n::Status::complete;
 int other=cells[off[f]]==carrier?cells[off[f]+1]:cells[off[f]];
 const auto label=g.entities.descend<3>(other,a);PS_ALWAYS_ASSERT(label.id==f&&label.dim==2);
 std::printf("NEARFACE_DATA {\"face\":%d,\"true_cell\":%d,\"origin\":[%.17g,%.17g,%.17g],\"destination\":[%.17g,%.17g,%.17g],\"vertices\":[",f,other,a[0],a[1],a[2],b[0],b[1],b[2]);
 for(int k=0;k<4;++k){int id=cv[4*other+k];std::printf("%s[%.17g,%.17g,%.17g]",k?",":"",coords[3*id],coords[3*id+1],coords[3*id+2]);}std::printf("]}\n");
 std::printf("NEARFACE face=%d lower_cell=%d chosen=%d inner=%.17g P=%.17g signed_A_over_P=%.17g signed_B_over_P=%.17g signed_target_over_P=%.17g status=%d parameter=%.17g\n",f,carrier,init,cache.face_inner[f],P,sign*A.value/P,sign*B.value/P,sign*T.value/P,int(state.status),state.parameter);
}return strict&&unsupported?1:0;}
