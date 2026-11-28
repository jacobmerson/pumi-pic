#include <pumipic_entity_native.hpp>
#ifdef PUMIPIC_TEST_PRECOMPUTED
#include <pumipic_entity_precomputed.hpp>
#endif
#include <Omega_h_build.hpp>
#include <team_policy.hpp>
#include <cstdio>
#include <memory>

namespace o=Omega_h;
namespace p=pumipic;
namespace n=p::entity_native;
using Fields=n::Members<p::MemberTypes<double[3],double[3],double,int,int>>;

template<class Length,class Flights> struct Sample {
  Length length;Flights flights;
  KOKKOS_INLINE_FUNCTION n::Action operator()(int pid,const n::Event<3>& event,
      o::Vector<3>& destination)const {
    length(pid)+=event.length;
    if(event.destination){
      ++flights(pid);
      if(flights(pid)<3){
        for(int d=0;d<3;++d)destination[d]=event.end[d]+(flights(pid)==1?-.0001:.0001)*(d+1);
      }
    }
    return n::Action::proceed;
  }
};

template<class Length> struct Tally {
  Length length;
  KOKKOS_INLINE_FUNCTION n::Action operator()(int pid,const n::Event<3>& event,
      o::Vector<3>&)const {length(pid)+=event.length;return n::Action::proceed;}
};

template<class Backend> int exercise(o::Mesh& mesh,const char* name){
  constexpr int first=Fields::size-2;
  const int count=mesh.nelems();
  typename Backend::kkLidView ppe("native/ppe",count);
  typename Backend::kkGidView gids("native/gids",count);
  o::parallel_for(count,OMEGA_H_LAMBDA(int e){ppe(e)=1;gids(e)=e;});
  auto policy=p::TeamPolicyAuto(count,32);
  std::unique_ptr<Backend> particles;
  if constexpr(std::is_same<Backend,p::SellCSigma<Fields>>::value)
    particles.reset(new Backend(policy,1024,1,count,count,ppe,gids));
  else particles.reset(new Backend(policy,count,count,ppe,gids));
  auto origin=particles->template native_member<0>();auto target=particles->template native_member<1>();
  auto length=particles->template native_member<2>();auto flights=particles->template native_member<3>();
  auto logical=particles->template native_member<4>();auto ids=particles->template native_member<first>();
  auto dims=particles->template native_member<first+1>();
  n::Workspace<typename Backend::memory_space> workspace;
  const auto vertices=mesh.ask_elem_verts();const auto xyz=mesh.coords();
  auto initialize=PS_LAMBDA(int e,int pid,bool mask){if(!mask)return;
    for(int d=0;d<3;++d){
      double x=0;for(int v=0;v<4;++v)x+=xyz[3*vertices[4*e+v]+d]/4.;
      origin(pid,d)=x;target(pid,d)=x+.0001*(d+1);
    }
    length(pid)=0;flights(pid)=0;logical(pid)=e;
    ids(pid)=e;dims(pid)=3;
  };
  std::array<double,3> factors{1e-8,1e-8,1e-8};
#ifdef PUMIPIC_TEST_PRECOMPUTED
  const auto cache=n::precomputed::prepare(mesh);PS_ALWAYS_ASSERT(cache.valid);
  n::PrecomputedGeometry geometry(mesh,cache);
#else
  n::Geometry<3> geometry(mesh,
      p::detail::native_geometry::neighbor_tolerances<3>(mesh,factors));
#endif
  const Sample<decltype(length),decltype(flights)> sample{length,flights};
  int failed=0;
  for(int budget:{1,64}){
    particles->parallel_for(initialize,"native_initialize_known_regions");
    workspace.reset(*particles);
    const auto status=workspace.status;const auto parameter=workspace.parameter;
    // No placement or classifier is called between these launches/flights.
    for(int launch=0;launch<4;++launch)
      n::walk_particles<3>(*particles,geometry,origin,target,workspace,sample,budget);
    o::Write<int> bad(1,0);const double expected=3*.0001*std::sqrt(14.);
    auto check=PS_LAMBDA(int e,int pid,bool mask){if(!mask)return;
      const bool valid=status(pid)==int(n::Status::complete)&&flights(pid)==3&&
          ids(pid)==e&&dims(pid)==3&&parameter(pid)==1&&
          Kokkos::abs(length(pid)-expected)<1e-12;
      if(!valid)Kokkos::atomic_inc(&bad[0]);
    };
    particles->parallel_for(check,"native_validate_sampled_flights");
    const int errors=o::HostRead<int>(bad)[0];failed+=errors;
    std::printf("NATIVE_PARTICLES backend=%s budget=%d particles=%d failures=%d\n",name,budget,count,errors);
  }
  // A real handoff commits position before reordering. Scratch is discarded
  // and reset; only application fields and entity ID/dimension are rebuilt.
  auto initialize_long=PS_LAMBDA(int e,int pid,bool mask){if(!mask)return;
    for(int d=0;d<3;++d){
      double x=0;for(int v=0;v<4;++v)x+=xyz[3*vertices[4*e+v]+d]/4.;
      origin(pid,d)=x;target(pid,d)=.81-.09*d;
    }
    length(pid)=0;flights(pid)=0;logical(pid)=e;ids(pid)=e;dims(pid)=3;
  };
  particles->parallel_for(initialize_long,"native_initialize_handoff_test");
  workspace.reset(*particles);
  int rebuilds=0;
  for(int launch=0;launch<64;++launch){
    const Tally<decltype(length)> tally{length};
    n::walk_particles<3>(*particles,geometry,origin,target,workspace,tally,1);
    const auto statuses=workspace.status;
    const int pending=particles->count_if(OMEGA_H_LAMBDA(int pid){
      return statuses(pid)==int(n::Status::active)||statuses(pid)==int(n::Status::yielded);
    },"native_handoff_pending");
    if(!pending)break;
    n::commit_handoff<3>(*particles,origin,target,workspace);
    typename Backend::kkLidView route("native/handoff_routes",particles->capacity());
    o::parallel_for(route.size(),OMEGA_H_LAMBDA(int pid){route(pid)=-1;});
    const auto g=geometry;
    auto routing=PS_LAMBDA(int,int pid,bool mask){if(mask)
      route(pid)=g.entities.owning_element({ids(pid),dims(pid)});
    };
    particles->parallel_for(routing,"native_handoff_owner");
    particles->rebuild(route);++rebuilds;
    // Reacquire all persistent slices after particle storage changes.
    origin=particles->template native_member<0>();target=particles->template native_member<1>();
    length=particles->template native_member<2>();flights=particles->template native_member<3>();
    logical=particles->template native_member<4>();ids=particles->template native_member<first>();
    dims=particles->template native_member<first+1>();
    workspace.reset(*particles);
  }
  o::Write<int> bad(1,0),seen(count,0);
  const auto statuses=workspace.status;
  auto verify_handoff=PS_LAMBDA(int,int pid,bool mask){if(!mask)return;
    const int id=logical(pid);bool valid=id>=0&&id<count;
    if(valid){
      Kokkos::atomic_inc(&seen[id]);o::Vector<3> delta;
      for(int d=0;d<3;++d){
        double start=0;for(int v=0;v<4;++v)start+=xyz[3*vertices[4*id+v]+d]/4.;
        delta[d]=(.81-.09*d)-start;
      }
      valid&=statuses(pid)==int(n::Status::complete)&&dims(pid)==3&&ids(pid)>=0&&
          Kokkos::abs(length(pid)-o::norm(delta))<1e-10;
    }
    if(!valid)Kokkos::atomic_inc(&bad[0]);
  };
  particles->parallel_for(verify_handoff,"native_validate_handoff");
  const o::HostRead<int> found(seen);
  int errors=o::HostRead<int>(bad)[0];
  for(int id=0;id<count;++id)if(found[id]!=1)++errors;
  if(rebuilds==0||particles->nPtcls()!=count)++errors;
  failed+=errors;
  std::printf("NATIVE_HANDOFF backend=%s rebuilds=%d particles=%d failures=%d\n",name,rebuilds,count,errors);
  return failed;
}

int main(int argc,char** argv){
  o::Library lib(&argc,&argv);auto mesh=o::build_box(lib.self(),OMEGA_H_SIMPLEX,1,1,1,3,3,3);
  int failures=exercise<p::CSR<Fields>>(mesh,"csr")+exercise<p::SellCSigma<Fields>>(mesh,"scs");
#ifdef PP_ENABLE_CAB
  failures+=exercise<p::DPS<Fields>>(mesh,"dps");
#endif
  return failures?1:0;
}
