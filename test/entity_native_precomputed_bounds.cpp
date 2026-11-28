#include <pumipic_entity_precomputed.hpp>
#include <Omega_h_build.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

namespace o=Omega_h;
namespace n=pumipic::entity_native;
using V=std::array<long double,3>;
V sub(V a,V b){for(int d=0;d<3;++d)a[d]-=b[d];return a;}
long double dot(V a,V b){long double s=0;for(int d=0;d<3;++d)s+=a[d]*b[d];return s;}
long double edge(V x,V a,V b){auto u=sub(b,a);x=sub(x,a);const auto t=std::max(0.L,std::min(1.L,dot(x,u)/dot(u,u)));
  for(int d=0;d<3;++d)x[d]-=t*u[d];return std::sqrt(dot(x,x));}
long double face(V x,V a,V b,V c){const auto u=sub(b,a),v=sub(c,a);auto w=sub(x,a);
  const auto uu=dot(u,u),uv=dot(u,v),vv=dot(v,v),wu=dot(w,u),wv=dot(w,v),det=uu*vv-uv*uv;
  const auto s=(vv*wu-uv*wv)/det,t=(uu*wv-uv*wu)/det;
  if(s>=0&&t>=0&&s+t<=1){for(int d=0;d<3;++d)w[d]-=s*u[d]+t*v[d];return std::sqrt(dot(w,w));}
  return std::min({edge(x,a,b),edge(x,a,c),edge(x,b,c)});
}

int exercise(o::Library& lib,double width){
  auto mesh=o::build_box(lib.self(),OMEGA_H_SIMPLEX,1,1,1,3,3,3);
  if(width!=1){const auto old=mesh.coords();o::Write<double> moved(old.size());
    o::parallel_for(old.size(),OMEGA_H_LAMBDA(int i){moved[i]=old[i]*(i%3==0?width:1);});mesh.set_coords(moved);}
  const auto cache=n::precomputed::prepare(mesh,1.25);PS_ALWAYS_ASSERT(cache.valid);
  const n::PrecomputedGeometry g(mesh,cache);
  constexpr int per_face=128;const int count=std::min(mesh.nents(2),64)*per_face;
  const auto fv=mesh.ask_verts_of(2),fe=mesh.ask_down(2,1).ab2b,ev=mesh.ask_verts_of(1);const auto xyz=mesh.coords();
  o::Write<double> endpoints(6*count),distance(3*count);o::Write<int> labels(6*count);
  o::parallel_for(count,OMEGA_H_LAMBDA(int id){
    const int f=id/per_face,sample=id%per_face,e=fe[3*f];
    const auto a=o::get_vector<3>(xyz,fv[3*f]),b=o::get_vector<3>(xyz,fv[3*f+1]),c=o::get_vector<3>(xyz,fv[3*f+2]);
    o::Vector<3> point;
    for(int d=0;d<3;++d)point[d]=double((id*37+d*127)%1024)/512.-1.;
    if(sample%4==0)point=a;
    if(sample%4==1)point=(a+b)/2.;
    if(sample%4==2)point=(a+b+c)/3.;
    if(sample%4==3&&sample<64){const auto normal=o::cross(b-a,c-a);point=(a+b+c)/3.+(sample%8==3?.5:1.5)*cache.face_inner[f]*normal/o::norm(normal);}
    o::Vector<3> origin,destination;
    for(int d=0;d<3;++d){const double delta=.0625*(d+1);origin[d]=point[d]-delta;destination[d]=point[d]+delta;endpoints[6*id+d]=origin[d];endpoints[6*id+3+d]=destination[d];}
    point=origin+.5*(destination-origin);
    distance[3*id]=o::norm(point-a);distance[3*id+1]=g.entities.edge_distance(e,point);distance[3*id+2]=g.entities.face_distance(f,point);
    const auto association=g.entities.descend<2>(f,point,false);
    labels[6*id]=association.id;labels[6*id+1]=association.dim;
    const auto star=g.entities.incident[2];
    for(int side=0;side<2;++side){
      const int first=star.a2ab[f],last=star.a2ab[f+1];
      const int cell=star.ab2b[Kokkos::min(first+side,last-1)];
      const auto root=g.entities.descend<3>(cell,point,true);
      labels[6*id+2+2*side]=root.id;labels[6*id+3+2*side]=root.dim;
    }
  },"precomputed_distance_oracle_queries");
  const o::HostRead<double> hx(xyz),hp(endpoints),hd(distance),inner(cache.face_inner);
  const o::HostRead<int> hf(fv),he(fe),hv(ev),hl(labels);
  auto vertex=[&](int id){return V{{hx[3*id],hx[3*id+1],hx[3*id+2]}};};
  int failures=0,covered=0;
  for(int id=0;id<count;++id){
    const int f=id/per_face,e=he[3*f];V point;
    for(int d=0;d<3;++d)point[d]=(static_cast<long double>(hp[6*id+d])+hp[6*id+3+d])/2;
    const auto a=vertex(hf[3*f]),delta=sub(point,a);
    const long double truth[3]={std::sqrt(dot(delta,delta)),edge(point,vertex(hv[2*e]),vertex(hv[2*e+1])),face(point,a,vertex(hf[3*f+1]),vertex(hf[3*f+2]))};
    for(int d=0;d<3;++d)if(std::abs(static_cast<long double>(hd[3*id+d])-truth[d])>cache.distance_error[d]){
      if(failures<8)std::printf("NATIVE_PRECOMPUTED_BOUND_FAILURE width=%g query=%d dim=%d error=%.21Lg bound=%.17g\n",width,id,d,std::abs(static_cast<long double>(hd[3*id+d])-truth[d]),cache.distance_error[d]);++failures;
    }
    if(truth[2]<=inner[f]){
      ++covered;bool valid=hl[6*id+1]>=0;
      for(int side=0;side<2;++side)valid&=hl[6*id]==hl[6*id+2+2*side]&&hl[6*id+1]==hl[6*id+3+2*side];
      if(!valid){if(failures<8)std::printf("NATIVE_PRECOMPUTED_CONSISTENCY_FAILURE width=%g query=%d\n",width,id);++failures;}
    }
  }
  o::Vector<3> origin=o::zero_vector<3>(),destination=origin;destination[0]=2;
  failures+=Kokkos::isfinite(g.flight_point_error(origin,destination));
  std::printf("NATIVE_PRECOMPUTED_BOUNDS width=%g distance_queries=%d supported_face_queries=%d failures=%d\n",width,3*count,covered,failures);
  return failures;
}
int admission_checks(o::Library& lib){
  auto mesh=o::build_box(lib.self(),OMEGA_H_SIMPLEX,1,1,1,3,3,3);
  const auto outside_envelope=n::precomputed::prepare(mesh,.5);
  int failures=outside_envelope.valid||outside_envelope.failure_stage!=1;
  const auto old=mesh.coords();o::Write<double> moved(old.size());
  o::parallel_for(old.size(),OMEGA_H_LAMBDA(int i){moved[i]=old[i]*(i%3==0?.001:1);});mesh.set_coords(moved);
  const auto thin=n::precomputed::prepare(mesh,1.25);
  failures+=thin.valid||thin.failure_stage!=5;
  std::printf("NATIVE_PRECOMPUTED_ADMISSION envelope_stage=%d thin_stage=%d failures=%d\n",
      outside_envelope.failure_stage,thin.failure_stage,failures);
  return failures;
}
int main(int argc,char** argv){o::Library lib(&argc,&argv);return exercise(lib,1)+exercise(lib,.03)+admission_checks(lib)?1:0;}
