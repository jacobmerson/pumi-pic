#ifndef PUMIPIC_ENTITY_EVENT_HPP
#define PUMIPIC_ENTITY_EVENT_HPP

#include "pumipic_entity_trace.hpp"
#include <Omega_h_align.hpp>

namespace pumipic { namespace detail { namespace entity {

enum class EventKind { destination, boundary, exited, uncertain };
template<int Dim>
struct EntityEvent {
  Location location;
  Location crossing; // Exact geometric crossing; independent of physical association.
  int exit_facet=-1;
  int source_region=-1; // Region used for this event; enables the next adjacency lookup.
  EventKind kind=EventKind::uncertain;
  o::Vector<Dim> point=o::zero_vector<Dim>();
  double fraction=0; // Relative to segment_anchor when one is supplied.
};

// Select from the entity star without constructing segment/cell intervals.
// A tolerance-associated position is not projected onto the entity: tests use
// its actual coordinates, preserving short path pieces inside the neighborhood.
template<int Dim>
OMEGA_H_DEVICE int outgoing_region(const EntityTraceGeometry<Dim>& geometry,Location start,
    const o::Vector<Dim>& origin,const o::Vector<Dim>& target,Location crossing={},int incoming=-1){
  if(start.id<0||start.dim<0||start.dim>Dim)return -2;
  const Location entity=crossing.dim>=0?crossing:start;
  if(entity.dim==Dim)return entity.id;
  if(entity.dim==Dim-1&&crossing.dim==Dim-1&&incoming>=0){
    const int next=geometry.across_face(entity.id,incoming);
    if(next!=-2)return next;
  }
  const auto displacement=target-origin;const auto& up=geometry.incident[entity.dim];
  int selected=-1;bool uncertain=false;
  for(int a=up.a2ab[entity.id];a<up.a2ab[entity.id+1];++a){
    const int cell=up.ab2b[a];bool rejected=false,ambiguous=false;
    if(crossing.dim>=0&&crossing.dim<Dim-1){
      // The contact is established independently of its physical tolerance
      // label. Rounded intersection coordinates must not select the incoming
      // region again; only the incident directional constraints remain.
      const int cone=geometry.entering_cone(cell,crossing,displacement);
      if(cone<0)continue;
      if(cone==0){uncertain=true;continue;}
      if(selected<0||geometry.entities.global_ids[Dim][cell]<geometry.entities.global_ids[Dim][selected])selected=cell;
      continue;
    }
    for(int v=0;v<=Dim;++v){
      const int face=geometry.opposite_facets[(Dim+1)*cell+v],sign=geometry.inward_signs[(Dim+1)*cell+v];
      if(!sign){ambiguous=true;continue;}
      const auto offset=geometry.plane_value(face,origin,false);
      const double distance=sign*offset.value;
      if(distance < -offset.error){rejected=true;break;}
      const int side=distance>offset.error?1:sign*geometry.plane_sign(face,origin,false);
      if(side<0){rejected=true;break;}
      // Only faces touching the actual start constrain its forward direction.
      // Farther faces are handled once, by the eventual exit calculation.
      if(side==0){
        const auto direction=geometry.plane_value(face,displacement,true);
        const double inward=sign*direction.value;
        if(inward < -direction.error){rejected=true;break;}
        if(!(inward>direction.error)&&sign*geometry.plane_sign(face,displacement,true)<0){rejected=true;break;}
      }
    }
    if(rejected)continue;
    if(ambiguous){uncertain=true;continue;}
    if(selected<0||geometry.entities.global_ids[Dim][cell]<geometry.entities.global_ids[Dim][selected])selected=cell;
  }
  return selected>=0?selected:(!uncertain&&geometry.on_domain_boundary(entity)?-1:-2);
}

// Used only when physical localization descends below the crossed facet.
// Physical proximity to an edge does not establish simultaneous face contact.
// Bound contact-time uncertainty from the selected intersection, then intersect
// facets whose contact times cannot be distinguished at that precision.
template<int Dim>
OMEGA_H_DEVICE Location confirmed_event_crossing(const EntityTraceGeometry<Dim>& geometry,
    int region,int exit,const o::Vector<Dim>& origin,
    const o::Vector<Dim>& displacement,double fraction){
  const auto start=geometry.plane_value(exit,origin,false);
  const auto slope=geometry.plane_value(exit,displacement,true);
  const double denominator=Kokkos::abs(slope.value)-slope.error;
  if(!(denominator>0))return {};
  constexpr double epsilon=2.2204460492503131e-16;
  const double time_error=(start.error+fraction*slope.error)/denominator+8*epsilon*fraction;
  int mask=0;
  for(int v=0;v<=Dim;++v){
    const int face=geometry.opposite_facets[(Dim+1)*region+v];
    if(face==exit){mask|=1<<v;continue;}
    const auto a=geometry.plane_value(face,origin,false);
    const auto b=geometry.plane_value(face,displacement,true);
    const double residual=a.value+fraction*b.value;
    const double error=a.error+fraction*b.error+(Kokkos::abs(b.value)+b.error)*time_error+
      8*epsilon*(Kokkos::abs(a.value)+Kokkos::abs(fraction*b.value));
    if(Kokkos::abs(residual)<=error)mask|=1<<v;
  }
  return geometry.entity_from_facets(region,mask);
}

// A ray entering through AB leaves through AC or BC according to which side
// of the ray contains the opposite vertex C. The inward edge orientation
// establishes the side containing A; no candidate intersection is needed.
// Return a local opposite-vertex index, or -1 for an ambiguous/vertex ray.
OMEGA_H_DEVICE int exit_edge_from_entry(const EntityTraceGeometry<2>& geometry,
    int region,int entry,const o::Vector<2>& origin,const o::Vector<2>& displacement){
  const auto& up=geometry.incident[1];
  if(!up.codes.size())return -1;
  int code=-1;
  for(int a=up.a2ab[entry];a<up.a2ab[entry+1];++a)
    if(up.ab2b[a]==region){code=up.codes[a];break;}
  if(code<0)return -1;
  const int local_edge=o::code_which_down(o::I8(code));
  const int opposite=3-o::simplex_down_template(2,1,local_edge,0)-
    o::simplex_down_template(2,1,local_edge,1);
  const int inward=geometry.inward_signs[3*region+opposite];
  if(!inward)return -1;
  const int vertex=geometry.entities.cell_entities[0][3*region+opposite];
  const auto offset=geometry.entities.vertex(vertex)-origin;
  const double a=displacement[0]*offset[1],b=displacement[1]*offset[0];
  const double side=a-b;
  const double error=16*2.2204460492503131e-16*(Kokkos::abs(a)+Kokkos::abs(b));
  if(!Kokkos::isfinite(side)||!Kokkos::isfinite(error)||!(Kokkos::abs(side)>error))return -1;
  const int endpoint=o::align_vert_index(2,side*inward>0?0:1,o::I8(code));
  return o::simplex_down_template(2,1,local_edge,endpoint);
}

// Adjacency-driven event walk. There is no feasible-interval construction or
// interval-based candidate selection. Intersections only advance the segment
// to its next event; the shared physical-tolerance classifier labels that event.
template<int Dim>
OMEGA_H_DEVICE EntityEvent<Dim> first_entity_event(const EntityTraceGeometry<Dim>& geometry,
    Location start,const o::Vector<Dim>& origin,const o::Vector<Dim>& target,Location crossing={},int incoming=-1,
    const o::Vector<Dim>* segment_anchor=nullptr){
  EntityEvent<Dim> result;result.location=start;result.crossing=crossing;result.point=origin;
  const int region=outgoing_region(geometry,start,origin,target,crossing,incoming);
  if(region<0){if(region==-1)result.kind=EventKind::exited;return result;}
  result.source_region=region;
  // Evaluate every intersection on the same straight segment. Repeatedly
  // interpolating from rounded intermediate crossings can amplify roundoff
  // by the aspect ratio, even when every adjacency decision is correct.
  const auto anchor=segment_anchor?*segment_anchor:origin;
  const auto displacement=target-anchor;
  double fraction=1;int exit=-1,nearby_facets=0;bool ambiguous_endpoint=false;
  // A face entry is already established by adjacency or forward-side tests.
  const int entry=crossing.dim==Dim-1?crossing.id:-1;
  int selected=-1;
  if constexpr(Dim==2){
    if(entry>=0&&start.dim==1&&start.id==entry)
      selected=exit_edge_from_entry(geometry,region,entry,anchor,displacement);
  }
  for(int visit=0;visit<=Dim;++visit){
    const int v=selected>=0?(selected+visit)%(Dim+1):visit;
    // Once the selected edge is crossed, the other edge cannot precede it.
    // On completion, still inspect the other edge's destination band so the
    // lowest-dimensional physical association is preserved.
    if(selected>=0&&exit>=0)break;
    const int face=geometry.opposite_facets[(Dim+1)*region+v];
    if(face==entry)continue;
    const int sign=geometry.inward_signs[(Dim+1)*region+v];if(!sign)return result;
    auto end=geometry.plane_value(face,target,false);
    if(Kokkos::abs(end.value)<=end.error)end=geometry.refined_plane_value(face,target);
    const double b=sign*end.value;
    if(!Kokkos::isfinite(b))return result;
    // Reuse the endpoint values if this is the final event. The subtree band
    // includes larger vertex/edge tolerances, so no descendant is pruned away.
    if(!(Kokkos::abs(b)>geometry.entities.subtree_plane_bands[face]+end.error))nearby_facets|=1<<v;
    if(b>=0)continue;
    if(b>=-end.error){ambiguous_endpoint=true;continue;}
    auto begin=geometry.plane_value(face,anchor,false);
    if(Kokkos::abs(begin.value)<=begin.error)begin=geometry.refined_plane_value(face,anchor);
    const double a=sign*begin.value;
    if(!Kokkos::isfinite(a)||a < -begin.error)return result;
    // Opposite endpoint signs make a-b a non-cancelling sum. Reuse the
    // endpoint evaluations instead of a third normal/direction evaluation.
    // If their combined error cannot certify the denominator, retain the
    // direct directional calculation used by the original event routine.
    double denominator=a-b;
    const double denominator_error=(begin.error+end.error+
      4*2.2204460492503131e-16*denominator)*(1+0x1p-48);
    if(!(denominator>denominator_error)){
      const auto direction=geometry.plane_value(face,displacement,true);
      const double slope=sign*direction.value;
      if(!(slope < -direction.error))return result;
      denominator=-slope;
    }
    const double t=a/denominator;
    // Zero-distance contacts belong to the entity's adjacency selection,
    // not to another positive-length event in the same element.
    if(!(t>0))return result;
    if(t<fraction){fraction=t;exit=face;}
  }
  if(exit<0&&ambiguous_endpoint)return result;
  // Entry exclusion removes an intersection decision, not the destination's
  // possible association with that face. Only evaluate its band on completion.
  if(exit<0&&entry>=0){
    const auto end=geometry.plane_value(entry,target,false);
    if(!Kokkos::isfinite(end.value))return result;
    if(!(Kokkos::abs(end.value)>geometry.entities.subtree_plane_bands[entry]+end.error))
      for(int v=0;v<=Dim;++v)if(geometry.opposite_facets[(Dim+1)*region+v]==entry)nearby_facets|=1<<v;
  }
  const auto point=exit<0?target:anchor+fraction*displacement;
  Location location;
  if(exit>=0)location=geometry.entities.template descend<Dim-1>(exit,point);
  else{
    location={region,Dim};
    for(int v=0;v<=Dim;++v)if(nearby_facets&(1<<v)){
      const int face=geometry.opposite_facets[(Dim+1)*region+v];
      location=geometry.entities.prefer(location,geometry.entities.template descend<Dim-1>(face,point,false));
    }
  }
  if(location.dim<0)return result;
  result.point=point;result.fraction=fraction;result.location=location;result.exit_facet=exit;
  result.kind=exit<0?EventKind::destination:EventKind::boundary;
  if(exit<0)result.crossing={};
  else{
    result.crossing={exit,Dim-1};
    if(location.dim<Dim-1){
      const auto contact=confirmed_event_crossing(geometry,region,exit,anchor,displacement,fraction);
      if(contact.dim<0){result.location=start;result.crossing=crossing;result.point=origin;result.fraction=0;result.kind=EventKind::uncertain;return result;}
      result.crossing=contact;
    }
  }
  return result;
}

}}} // namespace pumipic::detail::entity
#endif
