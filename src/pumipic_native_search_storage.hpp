#ifndef PUMIPIC_NATIVE_SEARCH_STORAGE_HPP
#define PUMIPIC_NATIVE_SEARCH_STORAGE_HPP

#include "pumipic_search_storage.hpp"
#include <utility>

namespace pumipic {
namespace detail {

template<class Backend> struct CabanaSearchBackend : std::false_type {};
template<class Members,class Space>
struct CabanaSearchBackend<DPS<Members,Space>> : std::true_type {};
template<class Members,class Space>
struct CabanaSearchBackend<CabM<Members,Space>> : std::true_type {};

// A borrowed, statically selected accessor. There is one representation and no
// per-access mode flag. size() counts particle tuples for either representation.
template<class Access,bool Cabana>
class NativeSearchField {
  Access access_;
public:
  NativeSearchField()=default;
  explicit NativeSearchField(Access access):access_(access){}
  KOKKOS_FORCEINLINE_FUNCTION std::size_t size() const {
    if constexpr(Cabana)return access_.size();
    else return access_.extent(0);
  }
  KOKKOS_FORCEINLINE_FUNCTION bool isAllocated() const {return size()!=0;}
  template<class... Indices>
  KOKKOS_FORCEINLINE_FUNCTION decltype(auto) operator()(Indices... indices) const {
    return access_(indices...);
  }
};

template<bool Cabana,class Field>
bool native_search_compatible(const Field&) {return true;}
template<bool Cabana,class T,class Device,class Memory,int VectorLength,int Stride>
bool native_search_compatible(const Segment<T,Device,Memory,VectorLength,Stride>& field) {
  return !field.isAllocated() || field.uses_view()!=Cabana;
}

template<bool Cabana,class Field>
Field native_search_field(Field field) {return field;}
template<bool Cabana,class T,class Device,class Memory,int VectorLength,int Stride>
auto native_search_field(const Segment<T,Device,Memory,VectorLength,Stride>& field) {
  if constexpr(Cabana) {
    using Access=typename Segment<T,Device,Memory,VectorLength,Stride>::SliceType;
    return NativeSearchField<Access,true>(field.native_slice());
  } else {
    using Access=typename Segment<T,Device,Memory,VectorLength,Stride>::ViewType;
    return NativeSearchField<Access,false>(field.native_view());
  }
}

template<std::size_t N,class Backend>
auto native_search_member(Backend& backend) {
  auto access=backend.template native_member<N>();
  return NativeSearchField<decltype(access),CabanaSearchBackend<Backend>::value>(access);
}

template<class Backend>
struct NativeSearchStorage {
  static constexpr int first=SearchStorage<typename Backend::Types>::first;
  using Integer=decltype(native_search_member<first>(std::declval<Backend&>()));
  using Point=decltype(native_search_member<first+5>(std::declval<Backend&>()));
  Integer element,next,face,last_exit,done;
  Point point,crossing;
  explicit NativeSearchStorage(Backend& backend):
    element(native_search_member<first>(backend)),next(native_search_member<first+1>(backend)),
    face(native_search_member<first+2>(backend)),last_exit(native_search_member<first+3>(backend)),
    done(native_search_member<first+4>(backend)),point(native_search_member<first+5>(backend)),
    crossing(native_search_member<first+6>(backend)){}
};

// Public single-step entry points also accept a base pointer. Concrete tracing
// implementations call the backend loop/reduction directly after one dispatch.
template<class Members,class Space,class Function>
void search_parallel_for(ParticleStructure<Members,Space>* particles,
    Function& function,const std::string& label) {
  pumipic::parallel_for(particles,function,label);
}
template<class Backend,class Function>
void search_parallel_for(Backend* particles,Function& function,const std::string& label) {
  particles->parallel_for(function,label);
}
template<class Members,class Space,class Predicate>
int search_count_if(ParticleStructure<Members,Space>* particles,
    Predicate predicate,const std::string& label) {
  return pumipic::parallel_count_if(particles,predicate,label);
}
template<class Backend,class Predicate>
int search_count_if(Backend* particles,Predicate predicate,const std::string& label) {
  return particles->count_if(predicate,label);
}

} // namespace detail
} // namespace pumipic
#endif
