#include <entity_native/pumipic_entity_hierarchy.hpp>
#include <Omega_h_build.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cfenv>

namespace o=Omega_h;
namespace b=pumipic::entity_native::proof;
using V=std::array<long double,3>;
V sub(V a,V c){for(int d=0;d<3;++d)a[d]-=c[d];return a;}
long double dot(V a,V c){long double s=0;for(int d=0;d<3;++d)s+=a[d]*c[d];return s;}
long double edge(V x,V u){const auto t=std::max(0.L,std::min(1.L,dot(x,u)/dot(u,u)));
  for(int d=0;d<3;++d)x[d]-=t*u[d];return std::sqrt(dot(x,x));}
long double face(V x,V u,V v){
  const auto uu=dot(u,u),uv=dot(u,v),vv=dot(v,v),xu=dot(x,u),xv=dot(x,v);
  const auto det=uu*vv-uv*uv,s=(vv*xu-uv*xv)/det,t=(uu*xv-uv*xu)/det;
  if(s>=0&&t>=0&&s+t<=1){for(int d=0;d<3;++d)x[d]-=s*u[d]+t*v[d];return std::sqrt(dot(x,x));}
  return std::min({edge(x,u),edge(x,v),edge(sub(x,u),sub(v,u))});
}

int distances(){
  constexpr int count=8192;
  o::Write<double> inputs(12*count),outputs(6*count);
  o::parallel_for(count,OMEGA_H_LAMBDA(int id){
    const double shift=id%2?1024:0.;o::Vector<3> a,origin,destination,c,e;
    for(int d=0;d<3;++d){
      a[d]=shift;origin[d]=shift+double((id*37+d*127)%1024)/512.-.5;
      destination[d]=shift+double((id*19+d*71)%1024)/512.-.5;
    }
    c=a;e=a;c[0]+=1;c[1]+=.25;e[0]+=.25;e[1]+=1;e[2]+=.125;
    if(id%8==0){origin=a;destination=a;}
    if(id%8==1){origin=c;destination=c;}
    if(id%8==2){origin=(a+c)/2.;destination=origin;}
    const double t=.375;
    const auto x=b::relative_point<3>(origin,destination,a,t),u=b::difference<3>(c,a),v=b::difference<3>(e,a);
    const b::Interval values[3]={b::norm(x),b::edge_distance(x,u),b::face_distance(x,u,v)};
    for(int k=0;k<3;++k){outputs[6*id+2*k]=values[k].lo;outputs[6*id+2*k+1]=values[k].hi;}
    for(int d=0;d<3;++d){inputs[12*id+d]=origin[d];inputs[12*id+3+d]=destination[d];inputs[12*id+6+d]=a[d];inputs[12*id+9+d]=c[d];}
  },"entity_proof_distance_checks");
  const o::HostRead<double> in(inputs),out(outputs);int failures=0;
  for(int id=0;id<count;++id){
    V x,u{{1,.25,0}},v{{.25,1,.125}};
    for(int d=0;d<3;++d)x[d]=static_cast<long double>(in[12*id+d])-in[12*id+6+d]+
        .375L*(static_cast<long double>(in[12*id+3+d])-in[12*id+d]);
    const long double truth[3]={std::sqrt(dot(x,x)),edge(x,u),face(x,u,v)};
    for(int k=0;k<3;++k){
      const double lo=out[6*id+2*k],hi=out[6*id+2*k+1];
      // Independent long-double reference is not used in the runtime bounds.
      if(!(std::isfinite(lo)&&std::isfinite(hi)&&lo<=truth[k]&&truth[k]<=hi)){
        if(failures<5)std::printf("BOUND_FAILURE id=%d kind=%d lo=%.17g true=%.21Lg hi=%.17g\n",id,k,lo,truth[k],hi);
        ++failures;
      }
    }
  }
  std::printf("NATIVE_BOUNDS distances=%d failures=%d\n",3*count,failures);
  return failures;
}

int gates(o::Library& lib){
  int failures=0;
  failures+=b::admit({0.,2e-10},1e-8,1e-12)!=b::Admission::unsupported;
  failures+=b::admit({.999e-8,1.001e-8},1e-8,2e-11)!=b::Admission::admitted;
  failures+=b::admit({2e-8,2.001e-8},1e-8,2e-11)!=b::Admission::outside;
  failures+=(b::Interval(1)/b::Interval(-1,1)).finite();
  failures+=(b::Interval(1e308)*b::Interval(1e308)).finite();
  o::Vector<3> p[4];for(int i=0;i<4;++i){p[i]=o::zero_vector<3>();if(i)p[i][i-1]=1;}
  auto bounds=b::tetrahedron_bounds(p);failures+=!bounds.valid;
  for(int i=0;i<4;++i)failures+=bounds.altitude[i]>(i?1.L:1/std::sqrt(3.L));
  failures+=bounds.diameter<std::sqrt(2.L);
  p[3][2]=0;failures+=b::tetrahedron_bounds(p).valid;
  p[3][2]=-1;failures+=b::tetrahedron_bounds(p).valid;
  auto mesh=o::build_box(lib.self(),OMEGA_H_SIMPLEX,1,1,1,2,2,2);
  // Strongly graded face bands exercise the mixed face-edge cover.
  o::Write<double> faces(mesh.nents(2));
  o::parallel_for(faces.size(),OMEGA_H_LAMBDA(int f){faces[f]=(f%5?1e-10:1e-7);});
  const auto hierarchy=b::build_hierarchy(mesh,faces,{{1e-13,1e-13,1e-13}});
  failures+=!hierarchy.geometric_valid;
  const o::HostRead<int> cells(mesh.ask_elem_verts()),edges(mesh.ask_down(3,1).ab2b),
      cell_faces(mesh.ask_down(3,2).ab2b);
  const o::HostRead<double> coords(mesh.coords()),alt(hierarchy.altitude),
      ei(hierarchy.inner[1]),eo(hierarchy.outer[1]),vi(hierarchy.inner[0]),fo(hierarchy.outer[2]);
  int checked=0;
  for(int cell=0;cell<mesh.nelems();++cell)for(int local=0;local<6;++local){
    const int edge_id=edges[6*cell+local];
    for(int endpoint=0;endpoint<2;++endpoint){
      const int v=o::simplex_down_template(3,1,local,endpoint),
          other=o::simplex_down_template(3,1,local,1-endpoint);
      const int vertex=cells[4*cell+v],second=cells[4*cell+other];
      long double length2=0;for(int d=0;d<3;++d){const long double delta=
          static_cast<long double>(coords[3*vertex+d])-coords[3*second+d];length2+=delta*delta;}
      const int f=cell_faces[4*cell+o::simplex_opposite_template(3,0,other)];
      const long double mixed=eo[edge_id]+std::sqrt(length2)*
          (static_cast<long double>(eo[edge_id])+fo[f])/alt[4*cell+other];
      failures+=vi[vertex]<mixed;++checked;
    }
    failures+=eo[edge_id]<ei[edge_id]+2e-13L;
  }
  // An impossible locality envelope must be rejected, not silently shrunk.
  const auto invalid=b::build_hierarchy(mesh,o::Reals(mesh.nents(2),.1),{{1e-13,1e-13,1e-13}});
  failures+=invalid.geometric_valid;
  std::printf("NATIVE_BOUNDS mixed_covers=%d gates_failures=%d\n",checked,failures);
  return failures;
}
int main(int argc,char** argv){
  o::Library lib(&argc,&argv);
  if(std::fegetround()!=FE_TONEAREST)return 2;
  return distances()+gates(lib)?1:0;
}
