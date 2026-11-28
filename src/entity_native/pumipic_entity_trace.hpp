#ifndef PUMIPIC_NATIVE_GEOMETRY_TRACE_HPP
#define PUMIPIC_NATIVE_GEOMETRY_TRACE_HPP

#include "pumipic_entity_location.hpp"
#include <optional>
#include <Omega_h_align.hpp>

namespace pumipic { namespace detail { namespace native_geometry {

template<int Dim,class Entities=EntityGeometry<Dim>>
struct EntityTraceGeometry {
  Entities entities;
  o::LOs facet_degrees;
  o::Read<o::I8> facet_alignment; // Borrowed Omega_h adjacency codes.
  o::Reals planes;
  static constexpr int plane_stride=Dim==2?4:9;

  EntityTraceGeometry(o::Mesh& mesh,const std::array<double,Dim>& tau):entities(mesh,tau){
    facet_degrees=mesh.ask_up(Dim-1,Dim).a2ab;
    facet_alignment=mesh.ask_down(Dim,Dim-1).codes;
    initialize_planes(mesh);
  }

  template<class ToleranceCache>
  EntityTraceGeometry(o::Mesh& mesh,const ToleranceCache& cached,o::Reals maps={},bool prepare_planes=true):entities(mesh,cached,maps){
    facet_degrees=mesh.ask_up(Dim-1,Dim).a2ab;
    facet_alignment=mesh.ask_down(Dim,Dim-1).codes;
    if(prepare_planes)initialize_planes(mesh);
  }

  template<int EntityDim>
  OMEGA_H_DEVICE Location classify(int id,bool known,const o::Vector<Dim>& origin,
      const o::Vector<Dim>& destination,double parameter,const o::Vector<Dim>& point)const {
    (void)origin;(void)destination;(void)parameter;
    return entities.template descend<EntityDim>(id,point,known);
  }
  OMEGA_H_DEVICE bool ambiguous_direction_within_band(int face,
      const o::Vector<Dim>& point,const o::Vector<Dim>& direction,double error)const {
    (void)face;(void)point;(void)direction;(void)error;return false;
  }
  OMEGA_H_DEVICE double flight_point_error(const o::Vector<Dim>& origin,
      const o::Vector<Dim>& destination)const {
    double scale=1;
    for(int d=0;d<Dim;++d)scale=Kokkos::max(scale,Kokkos::abs(origin[d])+Kokkos::abs(destination[d]));
    return 128*2.2204460492503131e-16*scale;
  }
  OMEGA_H_DEVICE double piece_length(const o::Vector<Dim>& begin,
      const o::Vector<Dim>& end,const o::Vector<Dim>& direction,double first,double last)const {
    (void)direction;(void)first;(void)last;return o::norm(end-begin);
  }

  // Shared face planes give scaled barycentric coordinates. Their scale
  // cancels from the segment crossing fraction, avoiding an inverse basis and
  // cancellation from subtracting two independently evaluated coordinates.
  void initialize_planes(o::Mesh& mesh){
    const auto face_vertices=entities.entity_vertices[Dim-1];
    const auto coordinates=entities.coordinates;
    o::Write<double> coefficients(plane_stride*mesh.nents(Dim-1));
    o::parallel_for(mesh.nents(Dim-1),OMEGA_H_LAMBDA(int face){
      const auto anchor=o::get_vector<Dim>(coordinates,face_vertices[Dim*face]);
      const auto u=o::get_vector<Dim>(coordinates,face_vertices[Dim*face+1])-anchor;
      o::Vector<Dim> normal,error;
      constexpr double epsilon=2.2204460492503131e-16;
      if constexpr(Dim==2){
        normal=o::perp(u);
        for(int d=0;d<Dim;++d)error[d]=2*epsilon*Kokkos::abs(normal[d]);
      }else{
        const auto v=o::get_vector<Dim>(coordinates,face_vertices[Dim*face+2])-anchor;
        normal=o::cross(u,v);
        for(int d=0;d<Dim;++d){const int j=(d+1)%3,k=(d+2)%3;
          error[d]=8*epsilon*(Kokkos::abs(u[j]*v[k])+Kokkos::abs(u[k]*v[j]));}
      }
      for(int d=0;d<Dim;++d){coefficients[plane_stride*face+d]=anchor[d];coefficients[plane_stride*face+Dim+d]=normal[d];if constexpr(Dim==3)coefficients[plane_stride*face+2*Dim+d]=error[d];}
    },"entity_trace_planes");
    planes=coefficients;

  }

  // Reuse Omega_h's face ordering instead of duplicating cell adjacency.
  OMEGA_H_DEVICE int face(int cell,int opposite_vertex) const {
    const int side=o::simplex_opposite_template(Dim,0,opposite_vertex);
    return entities.cell_entities[Dim-1][(Dim+1)*cell+side];
  }
  OMEGA_H_DEVICE int inward_sign(int cell,int opposite_vertex) const {
    // Omega_h simplex edges are counterclockwise in 2D; tetrahedron
    // faces are outward oriented in 3D. An edge rotation reverses its
    // direction; a triangular face rotation preserves its normal.
    // Valid cells are positively oriented.
    const int side=o::simplex_opposite_template(Dim,0,opposite_vertex);
    const auto code=facet_alignment[(Dim+1)*cell+side];
    const bool flipped=Dim==2?o::code_rotation(code)!=0:o::code_is_flipped(code);
    return (Dim==2?1:-1)*(flipped?-1:1);
  }

  OMEGA_H_DEVICE double subtree_plane_band(int face) const {
    return entities.subtree_plane_bands[face];
  }

  struct PlaneValue {double value=0,error=0;};
  OMEGA_H_DEVICE PlaneValue plane_value(int face,const o::Vector<Dim>& point,bool direction) const {
    PlaneValue result;double magnitude=0,coefficient_error=0;
    for(int d=0;d<Dim;++d){
      const double offset=direction?point[d]:point[d]-planes[plane_stride*face+d];
      const double product=planes[plane_stride*face+Dim+d]*offset;
      result.value+=product;magnitude+=Kokkos::abs(product);
      if constexpr(Dim==3)coefficient_error+=planes[plane_stride*face+2*Dim+d]*Kokkos::abs(offset);
    }
    // Bound the normal construction and dot-product arithmetic separately.
    // This arithmetic guard is unrelated to the physical entity tolerance.
    // In 2D the normal is a perpendicular edge difference: its component
    // construction bound is 2*epsilon*abs(normal). Absorbing those weights
    // gives the same 20-epsilon envelope, inflated for bound arithmetic.
    if constexpr(Dim==2)result.error=(20*2.2204460492503131e-16*(1+0x1p-48))*magnitude;
    else result.error=16*2.2204460492503131e-16*magnitude+2*coefficient_error;
    return result;
  }

  template<class Number>
  OMEGA_H_DEVICE Number plane_polynomial(int face,const o::Vector<Dim>& point,bool direction) const {
    const auto vertices=entities.entity_vertices[Dim-1];
    const auto a=entities.vertex(vertices[Dim*face]);
    const auto b=entities.vertex(vertices[Dim*face+1]);
    const auto u=bounded::difference<Number,Dim>(b,a);
    bounded::Vector<Number,Dim> offset;
    for(int d=0;d<Dim;++d)offset[d]=direction?Number(point[d]):Number(point[d])-Number(a[d]);
    if constexpr(Dim==2)return u[0]*offset[1]-u[1]*offset[0];
    else{
      const auto c=entities.vertex(vertices[Dim*face+2]);
      const auto v=bounded::difference<Number,Dim>(c,a);
      return bounded::dot(bounded::cross(u,v),offset);
    }
  }
  // Only unresolved plane signs take this branch. In particular a true
  // tangency is zero, and is eligible for a deterministic incident cell.
  KOKKOS_FUNCTION
#ifdef __CUDACC__
  __noinline__
#else
  __attribute__((noinline))
#endif
  int exact_plane_sign(int face,
      const o::Vector<Dim>& point,bool direction) const {
    return bounded::sign(plane_polynomial<bounded::Exact>(face,point,direction));
  }
  KOKKOS_FUNCTION
#ifdef __CUDACC__
  __noinline__
#else
  __attribute__((noinline))
#endif
  PlaneValue refined_plane_value(int face,const o::Vector<Dim>& point) const {
    const auto exact=plane_polynomial<bounded::Exact>(face,point,false);
    if(!exact.size)return {0,0};
    double value=0;
    // Three leading limbs retain 96 bits before binary64 rounding. Omitting
    // lower limbs and summing three terms costs less than four relative ULPs.
    for(int i=exact.size-1;i>=0&&i>=exact.size-3;--i)
      value+=::ldexp(double(exact.words[i]),exact.exponent+32*i);
    return {exact.polarity*value,8*2.2204460492503131e-16*value};
  }
  OMEGA_H_DEVICE int plane_sign(int face,const o::Vector<Dim>& point,bool direction) const {
    const auto value=plane_value(face,point,direction);
    if(value.value>value.error)return 1;
    if(value.value < -value.error)return -1;
    const int sign=bounded::sign(plane_polynomial<bounded::Ball>(face,point,direction));
    return sign==2?exact_plane_sign(face,point,direction):sign;
  }

  OMEGA_H_DEVICE int entity_count(int dimension) const {
    return dimension==0?Dim+1:(dimension==1?Dim*(Dim+1)/2:Dim+1);
  }
  // Intersect known incident facets through the simplex's downward adjacency.
  OMEGA_H_DEVICE Location entity_from_facets(int cell,int mask) const {
    int vertices=0;for(int v=0;v<=Dim;++v)vertices+=!(mask&(1<<v));
    const int dimension=vertices-1;
    if(dimension<0||dimension>=Dim)return {};
    for(int local=0;local<entity_count(dimension);++local){
      bool matches=true;
      for(int v=0;v<=dimension;++v){
        const int cell_vertex=dimension==0?local:o::simplex_down_template(Dim,dimension,local,v);
        if(mask&(1<<cell_vertex))matches=false;
      }
      if(matches)return {entities.cell_entities[dimension][entity_count(dimension)*cell+local],dimension};
    }
    return {};
  }

  OMEGA_H_DEVICE bool facet_contains(int face,Location location) const {
    if(location.dim==Dim-1)return face==location.id;
    for(int v=0;v<=location.dim;++v){
      const int vertex=location.dim==0?location.id:
          entities.entity_vertices[location.dim][(location.dim+1)*location.id+v];
      bool found=false;
      for(int k=0;k<Dim;++k)found |= entities.entity_vertices[Dim-1][Dim*face+k]==vertex;
      if(!found)return false;
    }
    return true;
  }

  // Called only for a confirmed topological crossing. Constraints not incident
  // on that entity are already strictly inside; only its tangent cone matters.
  // 1 enters or is tangent, -1 leaves, 0 is an unresolved orientation.
  OMEGA_H_DEVICE int entering_cone(int cell,Location crossing,
      const o::Vector<Dim>& displacement) const {
    bool ambiguous=false;
    for(int v=0;v<=Dim;++v){
      const int face=this->face(cell,v);
      if(!facet_contains(face,crossing))continue;
      const int sign=inward_sign(cell,v);
      if(!sign){ambiguous=true;continue;}
      const auto direction=plane_value(face,displacement,true);
      const double inward=sign*direction.value;
      if(inward < -direction.error)return -1;
      if(!(inward>direction.error)&&sign*plane_sign(face,displacement,true)<0)return -1;
    }
    return ambiguous?0:1;
  }

  // -2 means that this is not a supported manifold adjacency, so use geometry.
  OMEGA_H_DEVICE int across_face(int face,int incoming) const {
    const auto& up=entities.incident[Dim-1];
    const int first=up.a2ab[face],last=up.a2ab[face+1];
    if(last-first<1||last-first>2)return -2;
    int next=-1;bool found=false;
    for(int a=first;a<last;++a){const int cell=up.ab2b[a];if(cell==incoming)found=true;else next=cell;}
    return found?next:-2;
  }

  OMEGA_H_DEVICE bool on_domain_boundary(Location location) const {
    if(location.dim<0||location.dim>=Dim)return false;
    const auto& adjacency=entities.incident[location.dim];
    for(int a=adjacency.a2ab[location.id];a<adjacency.a2ab[location.id+1];++a){
      const int cell=adjacency.ab2b[a];
      for(int side=0;side<=Dim;++side){
        const int face=entities.cell_entities[Dim-1][(Dim+1)*cell+side];
        if(facet_degrees[face+1]-facet_degrees[face]!=1)continue;
        if(facet_contains(face,location))return true;
      }
    }
    return false;
  }

};

// Retained mesh-only geometry for ParticleTracer. Recreate the tracer when
// mesh topology/coordinates change, as with its existing affine-map cache.
struct MeshGeometryCache {
  double factor;
  std::optional<EntityTraceGeometry<2>> two;
  std::optional<EntityTraceGeometry<3>> three;
  MeshGeometryCache(o::Mesh& mesh,double tolerance,o::Reals maps={}):factor(tolerance){
    if(mesh.dim()==2)two.emplace(mesh,neighbor_tolerances<2>(mesh,{factor,factor}),maps);
    else {PS_ALWAYS_ASSERT(mesh.dim()==3);three.emplace(mesh,neighbor_tolerances<3>(mesh,{factor,factor,factor}),maps);}
  }
  template<int Dim> const EntityTraceGeometry<Dim>& get() const {
    if constexpr(Dim==2){PS_ALWAYS_ASSERT(two.has_value());return *two;}
    else {PS_ALWAYS_ASSERT(three.has_value());return *three;}
  }
};

}}} // namespace pumipic::detail::entity
#endif
