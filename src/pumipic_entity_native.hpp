#ifndef PUMIPIC_ENTITY_NATIVE_HPP
#define PUMIPIC_ENTITY_NATIVE_HPP

#include "pumipic_search_maps.hpp"
#include "entity_native/pumipic_entity_trace.hpp"
#include <particle_structs.hpp>
#include <type_traits>

namespace pumipic { namespace entity_native {
namespace e=detail::native_geometry;
template<int Dim> using Geometry=e::EntityTraceGeometry<Dim>;
namespace o=Omega_h;

enum class Status : int { unresolved=-1, active=0, complete=1, exited=2, yielded=3 };
enum class Action : int { proceed, terminate, handoff };

// Only the authoritative topological association migrates with the particle.
// Application position/destination and physics fields are not duplicated.
template<class Members> struct AppendState;
template<class... Fields> struct AppendState<MemberTypes<Fields...>> {
  using type=MemberTypes<Fields...,int,int>;
};
template<class UserMembers> using Members=typename AppendState<UserMembers>::type;

// Non-migrating execution workspace, indexed by the backend's native pid.
// A reset starts a new batch and is required after any rebuild/permutation,
// including rebuilds that leave capacity unchanged. Commit handoff first.
template<class Space> struct Workspace {
  Kokkos::View<double*,Space> parameter;
  Kokkos::View<int*,Space> status;
  const void* owner=nullptr;
  template<class Backend> void reset(Backend& particles) {
    const auto capacity=particles.capacity();
    if(parameter.extent(0)!=std::size_t(capacity)){
      parameter=decltype(parameter)("entity_native/parameter",capacity);
      status=decltype(status)("entity_native/status",capacity);
    }
    owner=&particles;
    Kokkos::deep_copy(parameter,0.);
    Kokkos::deep_copy(status,int(Status::complete));
    const auto statuses=status;
    auto activate=PS_LAMBDA(int,int pid,bool mask){if(mask)statuses(pid)=int(Status::active);};
    particles.parallel_for(activate,"entity_native_begin_batch");
  }
};

template<int Dim> struct State {
  o::Vector<Dim> origin,destination;
  e::Location location;
  double parameter=0;
  Status status=Status::active;
};

template<int Dim> struct Event {
  o::Vector<Dim> begin,end;
  e::Location location;
  int region=-1; // Local event result for element-based scoring, not ownership state.
  int exit_facet=-1;
  double length=0;
  bool destination=false;
  bool exterior=false;
};

KOKKOS_INLINE_FUNCTION bool equal(e::Location a,e::Location b) {
  return a.id==b.id&&a.dim==b.dim;
}

template<class Geometry,class=void> struct EntityContinuation : std::false_type {};
template<class Geometry> struct EntityContinuation<Geometry,
    std::void_t<decltype(Geometry::entity_continuation)>>
    : std::integral_constant<bool,Geometry::entity_continuation> {};

// Only constraints incident on the known entity participate. This is not a
// region-localization or stale-parent recovery search.
template<int Dim,class TraceGeometry>
KOKKOS_INLINE_FUNCTION int incident_region(const TraceGeometry& g,
    e::Location location,const o::Vector<Dim>& point,
    const o::Vector<Dim>& direction,double point_error) {
  if(location.id<0||location.dim<0||location.dim>Dim)return -2;
  if(location.dim==Dim)return location.id;
  const auto& up=g.entities.incident[location.dim];
  int selected=-1;bool multiple=false,entity_motion=false;
  for(int a=up.a2ab[location.id];a<up.a2ab[location.id+1];++a){
    const int cell=up.ab2b[a];bool rejected=false,along_entity=false;
    for(int v=0;v<=Dim;++v){
      const int face=g.face(cell,v);
      if(!g.facet_contains(face,location))continue;
      const int sign=g.inward_sign(cell,v);if(!sign)return -2;
      const auto offset=g.plane_value(face,point,false);
      double normal_size=0;
      for(int d=0;d<Dim;++d)
        normal_size+=Kokkos::abs(g.planes[TraceGeometry::plane_stride*face+Dim+d]);
      const double error=offset.error+normal_size*point_error;
      const double side=sign*offset.value;
      if(side < -error){rejected=true;break;}
      if(side>error)continue;
      const auto slope=g.plane_value(face,direction,true);
      if(sign*slope.value < -slope.error){rejected=true;break;}
      if(Kokkos::abs(slope.value)<=slope.error){
        const int slope_sign=g.plane_sign(face,direction,true);
        if(slope_sign==2){
          if(g.ambiguous_direction_within_band(face,point,direction,point_error)){
            along_entity=true;continue;
          }
          return -2;
        }
        if(sign*slope_sign<0){rejected=true;break;}
        if(slope_sign==0)along_entity=true;
      }
    }
    if(!rejected){
      if constexpr(EntityContinuation<TraceGeometry>::value){
        if(selected<0)selected=cell;else multiple=true;
        entity_motion|=along_entity;
      }else if(selected<0||g.entities.global_ids[Dim][cell]<g.entities.global_ids[Dim][selected])selected=cell;
    }
  }
  // Multiple geometrically permissible regions are an entity continuation,
  // never permission to select a canonical owner for traversal.
  if constexpr(EntityContinuation<TraceGeometry>::value)if(multiple||entity_motion)return -3;
  return selected>=0?selected:(g.on_domain_boundary(location)?-1:-2);
}

// The callback processes one true segment in event.region. It may change only
// the destination, and return a stop/handoff request. A changed destination
// begins a new flight at event.end, retaining the established entity.
// Actual relocation is an explicit caller operation requiring new placement.
template<int Dim,class Callback,class TraceGeometry>
KOKKOS_FUNCTION void walk(const TraceGeometry& g,State<Dim>& state,
    int pid,const Callback& callback,int budget) {
  if(state.status!=Status::active&&state.status!=Status::yielded)return;
  state.status=Status::active;
  auto direction=state.destination-state.origin;
  double roundoff=g.flight_point_error(state.origin,state.destination);
  if(!Kokkos::isfinite(roundoff)){state.status=Status::unresolved;return;}
  auto point=state.parameter==0?state.origin:
      (state.parameter==1?state.destination:state.origin+state.parameter*direction);
  int carrier=incident_region<Dim>(g,state.location,point,direction,roundoff);
  int incoming_face=-1;
  for(int step=0;step<budget;++step){
    if(carrier==-2){state.status=Status::unresolved;return;}
    if(carrier==-1){
      // Boundary births still receive a zero-length event for BC processing.
      Event<Dim> event;event.begin=point;event.end=point;
      event.location=state.location;event.exterior=true;
      const auto previous=state.destination;
      const Action action=callback(pid,event,state.destination);
      bool changed=false;
      for(int d=0;d<Dim;++d)changed|=state.destination[d]!=previous[d];
      if(action==Action::terminate){state.status=Status::complete;return;}
      if(!changed){state.status=Status::exited;return;}
      state.origin=point;state.parameter=0;direction=state.destination-point;
      roundoff=g.flight_point_error(point,state.destination);
      if(!Kokkos::isfinite(roundoff)){state.status=Status::unresolved;return;}
      carrier=incident_region<Dim>(g,state.location,point,direction,roundoff);incoming_face=-1;
      if(action==Action::handoff){state.status=Status::yielded;return;}
      continue;
    }
    const auto previous_target=state.destination;
    Event<Dim> event;event.begin=point;event.region=carrier;
    double next=1;int exit=-1,near_faces=0;
    e::Location location{carrier,Dim};
    if constexpr(EntityContinuation<TraceGeometry>::value){
      if(carrier==-3){
        location=g.entity_step(state.location,state.origin,state.destination,
            state.parameter,point,next,event.region);
        if(location.dim<0){state.status=Status::unresolved;return;}
      }
    }
    if(carrier>=0)for(int v=0;v<=Dim;++v){
      const int face=g.face(carrier,v),sign=g.inward_sign(carrier,v);
      if(!sign){state.status=Status::unresolved;return;}
      const auto target=g.plane_value(face,state.destination,false);
      if(Kokkos::abs(target.value)<=g.subtree_plane_band(face)+target.error)
        near_faces|=1<<v;
      if(face==incoming_face||sign*target.value>=-target.error)continue;
      const auto slope=g.plane_value(face,direction,true);
      if(!(sign*slope.value < -slope.error)){state.status=Status::unresolved;return;}
      auto start=g.plane_value(face,state.origin,false);
      if(Kokkos::abs(start.value)<=start.error)start=g.refined_plane_value(face,state.origin);
      const double t=-start.value/slope.value;
      if(!(t>state.parameter&&t<=1)){state.status=Status::unresolved;return;}
      if(t<next){next=t;exit=face;}
    }
    point=next==1?state.destination:state.origin+next*direction;
    if(exit>=0)location=g.template classify<Dim-1>(exit,true,state.origin,state.destination,next,point);
    else if(carrier>=0)for(int v=0;v<=Dim;++v)if(near_faces&(1<<v))
      location=g.entities.prefer(location,g.template classify<Dim-1>(g.face(carrier,v),false,state.origin,state.destination,next,point));
    if(location.dim<0){state.status=Status::unresolved;return;}
    event.end=point;event.location=location;event.exit_facet=exit;
    event.destination=exit<0&&next==1;
    event.length=g.piece_length(event.begin,event.end,direction,state.parameter,next);
    state.parameter=next;state.location=location;
    const int following=carrier==-3&&next<1?
        incident_region<Dim>(g,location,point,direction,roundoff):
        (exit<0?carrier:(location.dim==Dim-1?g.across_face(location.id,carrier):
        incident_region<Dim>(g,location,point,direction,roundoff)));
    event.exterior=following==-1;
    const Action action=callback(pid,event,state.destination);
    bool changed=false;
    for(int d=0;d<Dim;++d)changed|=state.destination[d]!=previous_target[d];
    if(changed){
      state.origin=point;state.parameter=0;direction=state.destination-point;
      roundoff=g.flight_point_error(point,state.destination);
      if(!Kokkos::isfinite(roundoff)){state.status=Status::unresolved;return;}
      incoming_face=-1;carrier=incident_region<Dim>(g,location,point,direction,roundoff);
    }else if(exit>=0||(carrier==-3&&next<1)){
      // A confirmed face crossing uses exactly Omega_h's opposite neighbor.
      // Lower-entity associations select only through their incident stars.
      carrier=following;
      incoming_face=exit;
    }
    if(action==Action::terminate){state.status=Status::complete;return;}
    if(!changed&&event.destination){state.status=Status::complete;return;}
    if(carrier<0&&carrier!=-3){state.status=carrier==-1?Status::exited:Status::unresolved;return;}
    if(action==Action::handoff){state.status=Status::yielded;return;}
  }
  state.status=Status::yielded;
}

// Canonical backend loop: persistent fields use native segments; execution
// scratch uses contiguous views and never participates in particle copying.
template<int Dim,class Backend,class Position,class Target,class Space,class Callback,class TraceGeometry>
void walk_particles(Backend& particles,const TraceGeometry& geometry,
    Position origin,Target destination,const Workspace<Space>& workspace,
    const Callback& callback,int budget) {
  PS_ALWAYS_ASSERT(budget>0);
  PS_ALWAYS_ASSERT(workspace.owner==&particles&&workspace.parameter.extent(0)==std::size_t(particles.capacity()));
  constexpr int first=Backend::Types::size-2;
  auto ids=particles.template native_member<first>();
  auto dims=particles.template native_member<first+1>();
  const auto parameters=workspace.parameter;
  const auto statuses=workspace.status;
  auto kernel=PS_LAMBDA(int,int pid,bool mask){
    if(!mask)return;
    State<Dim> state;
    for(int d=0;d<Dim;++d){state.origin[d]=origin(pid,d);state.destination[d]=destination(pid,d);}
    state.location={ids(pid),dims(pid)};state.parameter=parameters(pid);
    state.status=static_cast<Status>(statuses(pid));
    walk(geometry,state,pid,callback,budget);
    for(int d=0;d<Dim;++d){origin(pid,d)=state.origin[d];destination(pid,d)=state.destination[d];}
    ids(pid)=state.location.id;dims(pid)=state.location.dim;
    parameters(pid)=state.parameter;statuses(pid)=static_cast<int>(state.status);
  };
  particles.parallel_for(kernel,"entity_native_walk");
}

// Only a real handoff materializes the current physical position. A normal
// budget yield retains the original straight-flight anchor and parameter.
// After migration/rebuild, reset workspace and resume from this position.
template<int Dim,class Backend,class Position,class Target,class Space>
void commit_handoff(Backend& particles,Position origin,Target destination,
    const Workspace<Space>& workspace) {
  PS_ALWAYS_ASSERT(workspace.owner==&particles);
  const auto parameters=workspace.parameter;
  const auto statuses=workspace.status;
  auto commit=PS_LAMBDA(int,int pid,bool mask){
    if(!mask||statuses(pid)==int(Status::unresolved))return;
    const double t=parameters(pid);
    for(int d=0;d<Dim;++d)
      origin(pid,d)=t==0?origin(pid,d):(t==1?destination(pid,d):
          origin(pid,d)+t*(destination(pid,d)-origin(pid,d)));
    parameters(pid)=0;
  };
  particles.parallel_for(commit,"entity_native_commit_handoff");
}

}} // namespace pumipic::entity_native
#endif
