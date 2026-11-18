#ifndef PUMIPIC_TEST_SEARCH_MEMBER_READBACK_HPP
#define PUMIPIC_TEST_SEARCH_MEMBER_READBACK_HPP

#include <pumipic_search_storage.hpp>
#include <Omega_h_array.hpp>

template<class Slice,class Value>
struct FillSearchMember {
  Slice field;Value value;
  OMEGA_H_DEVICE void operator()(int pid) const {
    if constexpr(Slice::ViewType::rank==2){for(int d=0;d<3;++d)field(pid,d)=value;}
    else field(pid)=value;
  }
};

template<int Index,class Particle,class Value>
auto initialized_search_member(pumipic::ParticleStructure<Particle>* particles,Value value) {
  auto field=particles->template get<pumipic::SearchStorage<Particle>::first+Index>();
  Kokkos::parallel_for("test_initialize_search_member",field.size(),FillSearchMember<decltype(field),Value>{field,value});
  return field;
}

template<class Slice>
struct ReadSearchMember {
  Slice field;Omega_h::Write<typename Slice::Base> result;int components;
  OMEGA_H_DEVICE void operator()(int pid) const {
    if constexpr(Slice::ViewType::rank==2){for(int d=0;d<components;++d)result[components*pid+d]=field(pid,d);}
    else result[pid]=field(pid);
  }
};

// Test-only snapshots. Search itself never packs or unpacks its fields.
template<class Slice>
Omega_h::HostRead<typename Slice::Base> search_field_host(Slice field,int dimension=3) {
  using Value=typename Slice::Base;
  constexpr bool vector=Slice::ViewType::rank==2;
  const int components=vector?dimension:1;
  Omega_h::Write<Value> result(components*field.size());
  Kokkos::parallel_for("test_search_field_readback",field.size(),ReadSearchMember<Slice>{field,result,components});
  return Omega_h::HostRead<Value>(result);
}
#endif
