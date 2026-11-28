#include <pumipic_entity_precomputed.hpp>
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
namespace o=Omega_h;namespace p=pumipic;namespace n=p::entity_native;
using Members=n::Members<p::MemberTypes<double[3],double[3],int>>;
using DS=p::DPS<Members>;
constexpr int first=Members::size-2;
constexpr const char* version="scratch";
#include "walk_corpus.hpp"

struct Ignore {
  KOKKOS_INLINE_FUNCTION n::Action operator()(int,const n::Event<3>&,o::Vector<3>&)const {
    return n::Action::proceed;
  }
};
using Real=o::Write<double>;using Int=o::Write<int>;
struct Observe {
  Real length,point;Int region,face;
  KOKKOS_INLINE_FUNCTION n::Action operator()(int pid,const n::Event<3>& event,o::Vector<3>&)const {
    length[pid]+=event.length;region[pid]=event.region;face[pid]=event.exit_facet;
    for(int d=0;d<3;++d)point[3*pid+d]=event.end[d];
    return n::Action::proceed;
  }
};

int main(int argc,char**argv){
  o::Library lib(&argc,&argv);if(argc!=7||lib.world()->size()!=1)return 2;
  const auto counts=parse_ints(argv[3]);const auto ratios=parse_reals(argv[4]);
  const int repetitions=std::stoi(argv[5]),budget=std::stoi(argv[6]);
  auto mesh=o::read_mesh_file(argv[1],lib.self());HostMesh host(mesh,argv[2]);
  Kokkos::Timer preparation;
  std::array<double,3> factors{1e-8,1e-8,1e-8};
  double mesh_coordinate_limit=0;
  for(int i=0;i<host.xyz.size();++i)mesh_coordinate_limit=std::max(mesh_coordinate_limit,std::abs(host.xyz[i]));
  // uniform() has minimum 2^-54. This bounds every exponential draw from
  // this generator, not just the observed tracks in the selected prefixes.
  const double maximum_ratio=*std::max_element(ratios.begin(),ratios.end());
  const double input_limit=(mesh_coordinate_limit+maximum_ratio*host.mean_diameter*(54*std::log(2.)))*(1+1e-12);
  const auto cache=n::precomputed::prepare(mesh,input_limit);
  std::printf("PRECOMPUTED_ENVELOPE {\"valid\":%s,\"failure_stage\":%d,\"coordinate_limit\":%.17g,\"position_error\":%.17g,\"vertex_error\":%.17g,\"edge_error\":%.17g,\"face_error\":%.17g}\n",cache.valid?"true":"false",cache.failure_stage,cache.coordinate_limit,cache.position_error,cache.distance_error[0],cache.distance_error[1],cache.distance_error[2]);std::fflush(stdout);
  if(!cache.valid)return 3;
  n::PrecomputedGeometry geometry(mesh,cache);
  const o::HostRead<int> cell_faces(mesh.ask_down(3,2).ab2b);
  std::printf("NATIVE_SETUP {\"version\":\"%s\",\"elements\":%d,\"seconds\":%.9g}\n",version,mesh.nelems(),preparation.seconds());std::fflush(stdout);
  std::printf("BACKEND dps\n");
  int failures=0;
  for(int count:counts){
    std::vector<std::pair<int,int>> input(count);std::vector<int>hist(mesh.nelems(),0),prefix(mesh.nelems()+1,0);
    for(int id=0;id<count;++id){const int cell=host.seed(id,true);input[id]={cell,id};++hist[cell];}
    std::sort(input.begin(),input.end());std::partial_sum(hist.begin(),hist.end(),prefix.begin()+1);
    DS::kkLidView ppe("native_perf/ppe",mesh.nelems());auto hppe=Kokkos::create_mirror_view(ppe);
    for(int e=0;e<mesh.nelems();++e)hppe(e)=hist[e];Kokkos::deep_copy(ppe,hppe);
    DS::kkGidView gids;auto policy=p::TeamPolicyAuto(mesh.nelems(),32);
    DS particles(policy,mesh.nelems(),count,ppe,gids);
    Int active(particles.capacity(),0);
    auto logical=particles.template get<2>();
    auto label=PS_LAMBDA(int e,int pid,bool mask){if(mask){logical(pid)=e;active[pid]=1;}};particles.parallel_for(label,"native_perf_source_cell");Kokkos::fence();
    const o::HostRead<int> active_host(active);
    bool initialized=false;
    for(double ratio:ratios){host.describe(count,ratio);
      std::vector<int> cursor(mesh.nelems(),0);
      modify_on_host(particles,[&](auto& h){
        auto ids=h.template get<2>();auto origin=h.template get<0>();auto target=h.template get<1>();
        for(int pid=0;pid<particles.capacity();++pid){if(!active_host[pid])continue;
          int id=ids(pid);if(!initialized){const int e=id;id=input[prefix[e]+cursor[e]++].second;ids(pid)=id;}
          const auto ray=host.ray(id,true,ratio);
          for(int d=0;d<3;++d){origin(pid,d)=ray.a[d];target(pid,d)=ray.b[d];}
        }
      });initialized=true;
      std::uint64_t fingerprint=1469598103934665603ULL;
      for(int id=0;id<count;++id){auto ray=host.ray(id,true,ratio);for(int d=0;d<3;++d)for(double x:{ray.a[d],ray.b[d]}){fingerprint^=bits(x);fingerprint*=1099511628211ULL;}}
      const auto origin=particles.template native_member<0>(),target=particles.template native_member<1>();
      auto ids=particles.template native_member<first>();auto dims=particles.template native_member<first+1>();
      n::Workspace<typename DS::memory_space> workspace;workspace.reset(particles);
      const auto parameters=workspace.parameter;const auto statuses=workspace.status;
      Int placed_ids(particles.capacity(),-1),placed_dims(particles.capacity(),-1);
      const auto g=geometry;
      auto place=PS_LAMBDA(int e,int pid,bool mask){if(!mask)return;
        o::Vector<3> point;for(int d=0;d<3;++d)point[d]=origin(pid,d);
        // Explicit cold placement of known-inside samples; outside timed walks.
        const auto location=g.entities.template descend<3>(e,point);
        placed_ids[pid]=location.id;placed_dims[pid]=location.dim;
      };particles.parallel_for(place,"native_perf_cold_placement");Kokkos::fence();
      auto reset=PS_LAMBDA(int,int pid,bool mask){if(mask){ids(pid)=placed_ids[pid];dims(pid)=placed_dims[pid];parameters(pid)=0;statuses(pid)=int(n::Status::active);}};
      std::vector<double> times;int launches=0;
      for(int iteration=-1;iteration<repetitions;++iteration){
        particles.parallel_for(reset,"native_perf_reset");Kokkos::fence();Kokkos::Timer timer;
        launches=0;int pending;
        do {
          n::walk_particles<3>(particles,geometry,origin,target,workspace,Ignore{},budget);
          pending=particles.count_if(OMEGA_H_LAMBDA(int pid){return statuses(pid)==int(n::Status::yielded)||statuses(pid)==int(n::Status::active);},"native_perf_pending");
          ++launches;
        }while(pending&&launches<10000);
        Kokkos::fence();if(iteration>=0)times.push_back(1000*timer.seconds());
      }
      const int timed_failed=particles.count_if(OMEGA_H_LAMBDA(int pid){return statuses(pid)!=int(n::Status::complete)&&statuses(pid)!=int(n::Status::exited);},"native_perf_timed_failed");
      // A separate observed replay checks lengths and endpoint ownership.
      Real length(particles.capacity(),0),points(3*particles.capacity(),0);Int regions(particles.capacity(),-1),faces(particles.capacity(),-1);
      particles.parallel_for(reset,"native_perf_validate_reset");const Observe observer{length,points,regions,faces};
      int pending,validation_launches=0;
      do {
        n::walk_particles<3>(particles,geometry,origin,target,workspace,observer,budget);
        pending=particles.count_if(OMEGA_H_LAMBDA(int pid){return statuses(pid)==int(n::Status::yielded)||statuses(pid)==int(n::Status::active);},"native_perf_validation_pending");
      }while(pending&&++validation_launches<10000);
      const o::HostRead<double> hl(length),hp(points);const o::HostRead<int> hr(regions),hf(faces);
      const auto hs=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},statuses);
      int invalid=0;std::vector<bool> seen(count,false);std::ofstream failed("failures-"+std::string(version)+"-p"+std::to_string(count)+"-r"+std::to_string(ratio)+".jsonl");
      on_host(particles,[&](auto& h){const auto logical=h.template get<2>();
        for(int pid=0;pid<particles.capacity();++pid){if(!active_host[pid])continue;
          const int id=logical(pid);if(id<0||id>=count||seen[id]){++invalid;continue;}seen[id]=true;
          const auto ray=host.ray(id,true,ratio);double full=0;for(int d=0;d<3;++d)full+=(ray.b[d]-ray.a[d])*(ray.b[d]-ray.a[d]);full=std::sqrt(full);
          const double tolerance=128*std::numeric_limits<double>::epsilon()*(1+host.oracle.coordinate_scale+full)*std::max(1.,host.oracle.aspect)+host.oracle.guard;
          const int status=hs(pid),region=hr[pid];V point{hp[3*pid],hp[3*pid+1],hp[3*pid+2]};bool valid;
          if(status==int(n::Status::complete))valid=region>=0&&host.contains(region,ray.b,tolerance);
          else if(status==int(n::Status::exited)){
            valid=false;
            if(region>=0)for(int v=0;v<4;++v)valid|=host.on_face(cell_faces[4*region+v],point,tolerance);
          }else valid=false;
          const auto delta=sub(ray.b,ray.a),offset=sub(point,ray.a);long double square=0,dot=0;
          for(int d=0;d<3;++d){square+=delta[d]*delta[d];dot+=delta[d]*offset[d];}
          const long double t=square?dot/square:0;
          valid&=t>=-1e-12&&t<=1+1e-12;
          for(int d=0;d<3;++d)valid&=std::abs(offset[d]-t*delta[d])<=tolerance;
          valid&=std::abs(hl[pid]-double(t)*full)<=8*tolerance;
          if(host.oracle.box){const double expected=host.first_exit(ray);valid&=std::abs(hl[pid]-expected*full)<=8*tolerance;
            for(int d=0;d<3;++d)valid&=std::abs(point[d]-(ray.a[d]+expected*(ray.b[d]-ray.a[d])))<=tolerance;}
          if(!valid){++invalid;failed<<"{\"id\":"<<id<<",\"seed\":"<<ray.seed<<",\"status\":"<<status<<",\"region\":"<<region<<",\"face\":"<<hf[pid]<<",\"origin_bits\":[";
            for(int d=0;d<3;++d)failed<<(d?",":"")<<'"'<<std::hex<<bits(ray.a[d])<<std::dec<<'"';failed<<"],\"target_bits\":[";
            for(int d=0;d<3;++d)failed<<(d?",":"")<<'"'<<std::hex<<bits(ray.b[d])<<std::dec<<'"';failed<<"],\"length\":"<<std::setprecision(17)<<hl[pid]<<"}\n";}
        }
      });
      for(bool active:seen)if(!active)++invalid;
      const int unfinished=particles.count_if(OMEGA_H_LAMBDA(int pid){return statuses(pid)==int(n::Status::unresolved);},"native_perf_failed");
      invalid+=timed_failed;failures+=invalid+unfinished;std::sort(times.begin(),times.end());
      std::printf("NATIVE_PERF {\"version\":\"%s\",\"execution\":\"%s\",\"particles\":%d,\"elements\":%d,\"capacity\":%d,\"ratio\":%.17g,\"event_budget\":%d,\"median_ms\":%.9g,\"repetitions\":%d,\"launches\":%d,\"invalid\":%d,\"unresolved\":%d,\"ray_fingerprint\":\"%016llx\"}\n",version,Kokkos::DefaultExecutionSpace::name(),count,mesh.nelems(),int(particles.capacity()),ratio,budget,times[times.size()/2],repetitions,launches,invalid,unfinished,static_cast<unsigned long long>(fingerprint));std::fflush(stdout);
    }
  }
  return failures?1:0;
}
