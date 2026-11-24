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

// Particle inputs must be segments acquired from this particle structure.
// Arrays remain appropriate for mesh and element data.
template<class Backend,class Field>
void require_particle_field(Backend* particles,const Field& field,bool allow_empty=false) {
  static_assert(IsParticleSegment<std::decay_t<Field>>::value,
      "Particle fields must be accessed through particle-structure segments, not arrays");
  if constexpr(IsParticleSegment<std::decay_t<Field>>::value) {
    const auto* owner=static_cast<const typename Backend::structure_type*>(particles);
    const bool particle_field_is_owned=field.belongs_to(owner) ||
        (!field.isAllocated() && (allow_empty || particles->nPtcls()==0));
    PS_ALWAYS_ASSERT(particle_field_is_owned);
  }
}

template<bool Cabana,class Field>
auto native_search_field(const Field& field) {
  static_assert(IsParticleSegment<std::decay_t<Field>>::value,
      "Particle fields must be accessed through particle-structure segments, not arrays");
  if constexpr(IsParticleSegment<std::decay_t<Field>>::value)
    return field.template native_segment<Cabana>();
}

template<std::size_t N,class Backend>
auto native_search_member(Backend& backend) {
  return backend.template native_member<N>();
}

template<class Backend>
struct NativeSearchStorage {
  static constexpr int first=SearchStorage<typename Backend::Types>::first;
  using Integer=decltype(native_search_member<first>(std::declval<Backend&>()));
  using Point=decltype(native_search_member<first+5>(std::declval<Backend&>()));
  Integer element,next,face,last_exit,done;
  Point point,crossing;
  Integer entity_id,entity_dim,contact_id,contact_dim,incoming;
  Point position,segment_origin,segment_target,anchor;
  explicit NativeSearchStorage(Backend& backend):
    element(native_search_member<first>(backend)),next(native_search_member<first+1>(backend)),
    face(native_search_member<first+2>(backend)),last_exit(native_search_member<first+3>(backend)),
    done(native_search_member<first+4>(backend)),point(native_search_member<first+5>(backend)),
    crossing(native_search_member<first+6>(backend)),
    entity_id(native_search_member<first+7>(backend)),entity_dim(native_search_member<first+8>(backend)),
    contact_id(native_search_member<first+9>(backend)),contact_dim(native_search_member<first+10>(backend)),
    incoming(native_search_member<first+11>(backend)),position(native_search_member<first+12>(backend)),
    segment_origin(native_search_member<first+13>(backend)),
    segment_target(native_search_member<first+14>(backend)),anchor(native_search_member<first+15>(backend)){}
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
