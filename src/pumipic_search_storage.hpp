#ifndef PUMIPIC_SEARCH_STORAGE_HPP
#define PUMIPIC_SEARCH_STORAGE_HPP

#include <particle_structs.hpp>
#include <type_traits>

namespace pumipic {

template<class Members> struct AppendSearchMembers;
template<class... Fields>
struct AppendSearchMembers<MemberTypes<Fields...>> {
  using type=MemberTypes<Fields...,int,int,int,int,int,double[3],double[3],
      int,int,int,int,int,double[3],double[3],double[3],double[3]>;
};

// Application fields keep their existing indices. Search fields are appended
// and travel with the particle during rebuild and migration.
template<class Members>
using SearchMembers=typename AppendSearchMembers<Members>::type;

template<class Particle>
// Borrowed slices must be reacquired after a rebuild or migration.
struct SearchStorage {
  static_assert(Particle::size>=16,"Append search fields with SearchMembers");
  static constexpr int first=Particle::size-16;
  using PS=ParticleStructure<Particle>;
  using Integer=typename PS::template Slice<first>;
  using Point=typename PS::template Slice<first+5>;
  static_assert(std::is_same<typename PS::template DataType<first>,int>::value,
      "Search fields must be appended with SearchMembers");
  static_assert(std::is_same<typename PS::template DataType<first+5>,double[3]>::value,
      "Search point fields must have three components");
  Integer element,next,face,last_exit,done;
  Point point,crossing;
  Integer entity_id,entity_dim,contact_id,contact_dim,incoming;
  Point position,segment_origin,segment_target,anchor;
  explicit SearchStorage(PS* particles):element(particles->template get<first>()),
    next(particles->template get<first+1>()),face(particles->template get<first+2>()),
    last_exit(particles->template get<first+3>()),done(particles->template get<first+4>()),
    point(particles->template get<first+5>()),crossing(particles->template get<first+6>()),
    entity_id(particles->template get<first+7>()),entity_dim(particles->template get<first+8>()),
    contact_id(particles->template get<first+9>()),contact_dim(particles->template get<first+10>()),
    incoming(particles->template get<first+11>()),position(particles->template get<first+12>()),
    segment_origin(particles->template get<first+13>()),
    segment_target(particles->template get<first+14>()),anchor(particles->template get<first+15>()){}
};

// Preserve read-only tracer results while exposing canonical slice indexing.
template<class Slice>
class ReadOnlySearchField {
  Slice field_;
public:
  using Base=typename Slice::Base;
  using ViewType=typename Slice::ViewType;
  explicit ReadOnlySearchField(Slice field):field_(field){}
  PP_INLINE std::size_t size() const {return field_.size();}
  PP_INLINE bool isAllocated() const {return field_.isAllocated();}
  bool belongs_to(const void* owner) const {return field_.belongs_to(owner);}
  template<bool Cabana> auto native_segment() const {
    auto field=field_.template native_segment<Cabana>();
    return ReadOnlySearchField<decltype(field)>(field);
  }
  template<class... Indices>
  PP_INLINE const Base& operator()(Indices... indices) const {return field_(indices...);}
};

template<class Field>
struct IsParticleSegment<ReadOnlySearchField<Field>> : IsParticleSegment<Field> {};

template<class Particle> using SearchInteger=typename SearchStorage<Particle>::Integer;
template<class Particle> using SearchPoint=typename SearchStorage<Particle>::Point;

} // namespace pumipic
#endif
