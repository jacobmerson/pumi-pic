#include <pumipic_entity_native.hpp>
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

template<class Backend> int exercise(o::Mesh& mesh,const char* name){
  constexpr int first=Fields::size-4;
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
  auto dims=particles->template native_member<first+1>();auto parameter=particles->template native_member<first+2>();
  auto status=particles->template native_member<first+3>();
  const auto vertices=mesh.ask_elem_verts();const auto xyz=mesh.coords();
  auto initialize=PS_LAMBDA(int e,int pid,bool mask){if(!mask)return;
    for(int d=0;d<3;++d){
      double x=0;for(int v=0;v<4;++v)x+=xyz[3*vertices[4*e+v]+d]/4.;
      origin(pid,d)=x;target(pid,d)=x+.0001*(d+1);
    }
    length(pid)=0;flights(pid)=0;logical(pid)=e;
    ids(pid)=e;dims(pid)=3;parameter(pid)=0;status(pid)=int(n::Status::active);
  };
  std::array<double,3> factors{1e-8,1e-8,1e-8};
  n::Geometry<3> geometry(mesh,
      p::detail::native_geometry::neighbor_tolerances<3>(mesh,factors));
  const Sample<decltype(length),decltype(flights)> sample{length,flights};
  int failed=0;
  for(int budget:{1,64}){
    particles->parallel_for(initialize,"native_initialize_known_regions");
    // No placement or classifier is called between these launches/flights.
    for(int launch=0;launch<4;++launch)
      n::walk_particles<3>(*particles,geometry,origin,target,sample,budget);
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
