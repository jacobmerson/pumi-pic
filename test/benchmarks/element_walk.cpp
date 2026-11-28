// Real-mesh, fixed-ray walk sweep. All live particle fields are DS-owned.
// No physics, no multiprecision, and no independent oracle in timed kernels.
#include "element_reference/pumipic_adjacency.hpp"
#ifndef PUMIPIC_ELEMENT_REFERENCE_SNAPSHOT
#error "Element benchmark must use the frozen element-only reference"
#endif
#include <team_policy.hpp>
#include <Omega_h_file.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#ifdef PP_USE_CUDA
#include <cuda_runtime_api.h>
#endif
namespace o=Omega_h;namespace p=pumipic;
using Members=p::SearchMembers<p::MemberTypes<p::Vector3d,p::Vector3d,int>>;
using DS=p::DPS<Members>;using PS=p::ParticleStructure<Members>;
using I=p::SearchInteger<Members>;using X=p::SearchPoint<Members>;
using V=std::array<double,3>;using LD=std::array<long double,3>;
LD sub(const V&a,const V&b){return {static_cast<long double>(a[0])-b[0],static_cast<long double>(a[1])-b[1],static_cast<long double>(a[2])-b[2]};}
long double determinant(const LD&a,const LD&b,const LD&c){return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0]);}
std::uint64_t mix(std::uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
double uniform(std::uint64_t x){return (double(mix(x)>>11)+.5)*0x1p-53;}
std::uint64_t bits(double x){std::uint64_t y;std::memcpy(&y,&x,8);return y;}
struct Oracle{bool box=false;double axes[3][3]{},lo[3]{},hi[3]{},guard=0,coordinate_scale=1,aspect=1;};
struct Ray{V a,b;int seed;double diameter;};
#include "walk_mesh.hpp"
template<class Function>void on_host(DS&particles,Function&&function){
 if constexpr(std::is_same<typename DS::memory_space,Kokkos::HostSpace>::value)function(particles);
 else{std::unique_ptr<typename DS::template Mirror<Kokkos::HostSpace>> mirror(particles.template copy<Kokkos::HostSpace>());function(*mirror);}
}
template<class Function>void modify_on_host(DS&particles,Function&&function){
 if constexpr(std::is_same<typename DS::memory_space,Kokkos::HostSpace>::value)function(particles);
 else{std::unique_ptr<typename DS::template Mirror<Kokkos::HostSpace>>mirror(particles.template copy<Kokkos::HostSpace>());function(*mirror);particles.copyParticleData(mirror.get());}
}
struct Outputs{std::vector<int>parents,faces;std::vector<V>points;};
std::vector<int>parse_ints(const std::string&s){std::vector<int>out;std::stringstream in(s);std::string item;while(std::getline(in,item,','))out.push_back(std::stoi(item));return out;}
std::vector<double>parse_reals(const std::string&s){std::vector<double>out;std::stringstream in(s);std::string item;while(std::getline(in,item,','))out.push_back(std::stod(item));return out;}
int main(int argc,char**argv){
 o::Library lib(&argc,&argv);if(argc!=8||lib.world()->size()!=1){std::fprintf(stderr,"mesh metadata counts_csv ratios_csv repetitions rounds source(volume|element)\n");return 2;}
 const int repetitions=std::stoi(argv[5]),rounds=std::stoi(argv[6]);const bool volume=std::string(argv[7])=="volume";const auto counts=parse_ints(argv[3]);const auto ratios=parse_reals(argv[4]);
 auto mesh=o::read_mesh_file(argv[1],lib.self());if(mesh.dim()!=3)return 2;HostMesh host(mesh,argv[2]);
 // Prepare vertex-to-region adjacency on the owning mesh, not a temporary copy.
 mesh.ask_up(0,3);
 Kokkos::Timer preparation;auto maps=p::compute_search_maps(mesh);o::Reals areas;
 areas=o::measure_elements_real(&mesh);const char*algorithm="element";
 std::printf("WALK_SETUP {\"algorithm\":\"%s\",\"elements\":%d,\"cache_seconds\":%.9g,\"box_reference\":%s}\n",algorithm,mesh.nelems(),preparation.seconds(),host.oracle.box?"true":"false");std::fflush(stdout);
 int all_invalid=0;
 for(int count:counts){
#ifdef PP_USE_CUDA
  size_t free=0,total=0;cudaMemGetInfo(&free,&total);const size_t estimate=size_t(count)*sizeof(typename DS::soa_type)/DS::vector_length*1.1+size_t(mesh.nelems())*4+128*1024*1024;
  if(free<estimate){std::printf("WALK_SKIP {\"particles\":%d,\"reason\":\"insufficient_device_memory\",\"free_bytes\":%zu,\"estimated_bytes\":%zu}\n",count,free,estimate);std::fflush(stdout);continue;}
#endif
  std::vector<std::pair<int,int>>input(count);std::vector<int>ppe_host(mesh.nelems(),0),prefix(mesh.nelems()+1,0);for(int id=0;id<count;++id){int e=host.seed(id,volume);input[id]={e,id};++ppe_host[e];}std::sort(input.begin(),input.end());std::partial_sum(ppe_host.begin(),ppe_host.end(),prefix.begin()+1);
  DS::kkLidView ppe("sweep_particles_per_cell",mesh.nelems());auto hppe=Kokkos::create_mirror_view(ppe);for(int e=0;e<mesh.nelems();++e)hppe(e)=ppe_host[e];Kokkos::deep_copy(ppe,hppe);auto policy=p::TeamPolicyAuto(mesh.nelems(),32);DS::kkGidView gids;
  std::unique_ptr<DS>particles(new DS(policy,mesh.nelems(),count,ppe,gids));auto ids=particles->template get<2>();
  auto identify=PS_LAMBDA(int e,int pid,bool mask){if(mask)ids(pid)=e;};particles->parallel_for(identify,"initial_source_cell");Kokkos::fence();
  bool inputs_initialized=false;
  for(double ratio:ratios){host.describe(count,ratio);
   std::vector<int>cursor(mesh.nelems(),0);std::uint64_t fingerprint=1469598103934665603ULL;
   modify_on_host(*particles,[&](auto&h){auto idfield=h.template get<2>();auto origin=h.template get<0>();auto target=h.template get<1>();
    // On the first ratio, ID temporarily stores source cell. For subsequent
    // ratios regenerate positions directly from the already stable logical ID.
    for(int pid=0;pid<count;++pid){int id;
     if(!inputs_initialized){int e=idfield(pid);if(e<0||e>=mesh.nelems()||cursor[e]>=ppe_host[e])throw std::runtime_error("source slot mapping failed");id=input[prefix[e]+cursor[e]++].second;idfield(pid)=id;}else id=idfield(pid);
     auto ray=host.ray(id,volume,ratio);for(int d=0;d<3;++d){origin(pid,d)=ray.a[d];target(pid,d)=ray.b[d];}
    }
   });
   inputs_initialized=true;
   for(int id=0;id<count;++id){auto ray=host.ray(id,volume,ratio);for(int d=0;d<3;++d)for(double x:{ray.a[d],ray.b[d]}){fingerprint^=bits(x);fingerprint*=1099511628211ULL;}}
   int outside_seed=0;for(int id=0;id<count;++id){auto ray=host.ray(id,volume,ratio);if(!host.contains(ray.seed,ray.b,0))++outside_seed;}
   std::printf("WALK_FLIGHTS {\"particles\":%d,\"ratio\":%.17g,\"starts\":\"%s\",\"destinations_outside_seed\":%d}\n",count,ratio,host.uniform_starts?"uniform":"centroid",outside_seed);std::fflush(stdout);
   p::SearchStorage<Members> state(static_cast<PS*>(particles.get()));I elements=state.element,next=state.next,faces=state.face,exits=state.last_exit,done=state.done;X points=state.point;auto origin=particles->template get<0>();auto target=particles->template get<1>();
   p::RemoveParticleOnGeometricModelExit<Members,decltype(origin)> builtin(mesh,false);
   auto restore=PS_LAMBDA(int e,int pid,bool mask){if(mask){elements(pid)=e;done(pid)=0;}};
   Outputs reference;bool have_reference=false;
   for(int round=0;round<rounds;++round){
    for(int step=0;step<
      1
      ;++step){
     const int mode=0;
     std::vector<double>samples;bool found=true;
     for(int iteration=-1;iteration<repetitions;++iteration){particles->parallel_for(restore,"restore_search_seed");Kokkos::fence();Kokkos::Timer timer;
      if(mode==0)found=p::trace_particle_through_mesh_dim<3>(mesh,static_cast<PS*>(particles.get()),origin,target,ids,elements,next,false,faces,points,exits,100000,false,builtin,areas,done,1e-8,maps
       );
      Kokkos::fence();if(iteration>=0)samples.push_back(1000*timer.seconds());if(!found)break;
     }
     const bool timed_ok=found;
     particles->parallel_for(restore,"element_perf_observed_seed");Kokkos::fence();
     p::RemoveParticleOnGeometricModelExit<Members,decltype(origin)> observed(mesh,true);
     found=p::trace_particle_through_mesh_dim<3>(mesh,static_cast<PS*>(particles.get()),origin,target,ids,elements,next,true,faces,points,exits,100000,false,observed,areas,done,1e-8,maps)&&timed_ok;
     Outputs result;result.parents.resize(count);result.faces.resize(count);result.points.resize(count);std::vector<bool>seen(count,false);int invalid=0,mismatch=0;std::ofstream failed("walk-failures-"+std::string(algorithm)+"-p"+std::to_string(count)+"-r"+std::to_string(ratio)+"-m"+std::to_string(mode)+"-round"+std::to_string(round)+".jsonl");
     on_host(*particles,[&](auto&h){p::detail::NativeSearchStorage<std::decay_t<decltype(h)>>out(h);auto hi=h.template get<2>();auto ha=h.template get<0>();auto hb=h.template get<1>();
      for(int pid=0;pid<count;++pid){int id=hi(pid);if(id<0||id>=count||seen[id]){++invalid;continue;}seen[id]=true;auto ray=host.ray(id,volume,ratio);double full=0;for(int d=0;d<3;++d)full+=(ray.b[d]-ray.a[d])*(ray.b[d]-ray.a[d]);full=std::sqrt(full);double tolerance=128*std::numeric_limits<double>::epsilon()*(1+host.oracle.coordinate_scale+full)*std::max(1.,host.oracle.aspect)+host.oracle.guard;
       int parent=out.element(pid),face=out.face(pid);V point;bool valid=out.done(pid);for(int d=0;d<3;++d){point[d]=out.point(pid,d);valid&=bits(ha(pid,d))==bits(ray.a[d])&&bits(hb(pid,d))==bits(ray.b[d]);}
       double expected=host.oracle.box?host.first_exit(ray):1;
       if(parent>=0){valid&=host.contains(parent,ray.b,tolerance);if(host.oracle.box)valid&=(1-expected)*full<=tolerance;}
       else{valid&=parent==-1&&host.on_face(face,point,tolerance);auto delta=sub(ray.b,ray.a),offset=sub(point,ray.a);long double norm2=0,dot=0;for(int d=0;d<3;++d){norm2+=delta[d]*delta[d];dot+=delta[d]*offset[d];}long double t=norm2?dot/norm2:0;valid&=t>=-1e-12&&t<=1+1e-12;for(int d=0;d<3;++d)valid&=std::abs(offset[d]-t*delta[d])<=tolerance;
        if(host.oracle.box)for(int d=0;d<3;++d)valid&=std::abs(point[d]-(ray.a[d]+expected*(ray.b[d]-ray.a[d])))<=tolerance;
       }
       result.parents[id]=parent;result.faces[id]=face;result.points[id]=point;
       if(have_reference){bool same=(parent==reference.parents[id]&&face==reference.faces[id]);for(int d=0;d<3;++d)same&=std::abs(point[d]-reference.points[id][d])<=tolerance;if(!same)++mismatch;}
       if(!valid){++invalid;failed<<"{\"id\":"<<id<<",\"seed\":"<<ray.seed<<",\"parent\":"<<parent<<",\"face\":"<<face<<",\"done\":"<<out.done(pid)<<",\"origin_bits\":[";for(int d=0;d<3;++d)failed<<(d?",":"")<<'"'<<std::hex<<bits(ray.a[d])<<std::dec<<'"';failed<<"],\"target_bits\":[";for(int d=0;d<3;++d)failed<<(d?",":"")<<'"'<<std::hex<<bits(ray.b[d])<<std::dec<<'"';failed<<"],\"point\":["<<std::setprecision(17)<<point[0]<<','<<point[1]<<','<<point[2]<<"],\"expected_fraction\":"<<expected<<"}\n";}
      }
     });
     for(bool present:seen)if(!present)++invalid;if(!have_reference){reference=result;have_reference=true;}std::sort(samples.begin(),samples.end());all_invalid+=invalid+mismatch+!found;
     std::printf("REAL_WALK {\"algorithm\":\"%s\",\"execution\":\"%s\",\"mode\":%d,\"round\":%d,\"particles\":%d,\"elements\":%d,\"particles_per_element\":%.9g,\"capacity\":%d,\"source\":\"%s\",\"ratio\":%.17g,\"ray_fingerprint\":\"%016llx\",\"median_ms\":%.9g,\"repetitions\":%zu,\"found\":%s,\"invalid\":%d,\"mismatch\":%d,\"box_reference\":%s}\n",algorithm,Kokkos::DefaultExecutionSpace::name(),mode,round,count,mesh.nelems(),double(count)/mesh.nelems(),int(particles->capacity()),volume?"volume":"element",ratio,static_cast<unsigned long long>(fingerprint),samples.empty()?0:samples[samples.size()/2],samples.size(),found?"true":"false",invalid,mismatch,host.oracle.box?"true":"false");std::fflush(stdout);
    }
   }
  }
 }
 return all_invalid?1:0;
}
