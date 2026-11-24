#ifndef PUMIPIC_ENTITY_TRACE_HPP
#define PUMIPIC_ENTITY_TRACE_HPP

#include "pumipic_entity_location.hpp"

namespace pumipic { namespace detail { namespace entity {

template<int Dim>
struct EntityTraceGeometry {
  EntityGeometry<Dim> entities;
  o::Few<o::Adj,Dim> incident;
  o::LOs facet_degrees,opposite_facets,inward_signs;
  o::Reals planes;

  EntityTraceGeometry(o::Mesh& mesh,const std::array<double,Dim>& tau):entities(mesh,tau){
    for(int d=0;d<Dim;++d)incident[d]=mesh.ask_up(d,Dim);
    facet_degrees=mesh.ask_up(Dim-1,Dim).a2ab;
    initialize_planes(mesh);
  }

  EntityTraceGeometry(o::Mesh& mesh,const EntityTolerances<Dim>& cached):entities(mesh,cached){
    for(int d=0;d<Dim;++d)incident[d]=mesh.ask_up(d,Dim);
    facet_degrees=mesh.ask_up(Dim-1,Dim).a2ab;
    initialize_planes(mesh);
  }

  // Shared face planes give scaled barycentric coordinates. Their scale
  // cancels from the segment crossing fraction, avoiding an inverse basis and
  // cancellation from subtracting two independently evaluated coordinates.
  void initialize_planes(o::Mesh& mesh){
    const auto face_vertices=entities.entity_vertices[Dim-1];
    const auto coordinates=entities.coordinates;
    o::Write<double> coefficients(3*Dim*mesh.nents(Dim-1));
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
      for(int d=0;d<Dim;++d){coefficients[3*Dim*face+d]=anchor[d];coefficients[3*Dim*face+Dim+d]=normal[d];coefficients[3*Dim*face+2*Dim+d]=error[d];}
    },"entity_trace_planes");
    planes=coefficients;
    o::Write<int> faces((Dim+1)*mesh.nelems());
    const auto down=entities.cell_entities[Dim-1];
    o::parallel_for(mesh.nelems(),OMEGA_H_LAMBDA(int cell){
      for(int side=0;side<=Dim;++side)for(int v=0;v<=Dim;++v){
        bool included=false;
        for(int k=0;k<Dim;++k)included |= o::simplex_down_template(Dim,Dim-1,side,k)==v;
        if(!included)faces[(Dim+1)*cell+v]=down[(Dim+1)*cell+side];
      }
    },"entity_trace_opposite_faces");
    opposite_facets=faces;
    o::Write<int> signs((Dim+1)*mesh.nelems());
    const auto geometry=*this;
    o::parallel_for(mesh.nelems(),OMEGA_H_LAMBDA(int cell){
      for(int v=0;v<=Dim;++v){
        const auto point=geometry.entities.vertex(geometry.entities.cell_entities[0][(Dim+1)*cell+v]);
        const auto value=geometry.plane_value(faces[(Dim+1)*cell+v],point,false);
        signs[(Dim+1)*cell+v]=value.value>value.error?1:(value.value < -value.error?-1:0);
      }
    },"entity_trace_face_orientations");
    inward_signs=signs;
  }

  struct PlaneValue {double value=0,error=0;};
  OMEGA_H_DEVICE PlaneValue plane_value(int face,const o::Vector<Dim>& point,bool direction) const {
    PlaneValue result;double magnitude=0,coefficient_error=0;
    for(int d=0;d<Dim;++d){
      const double offset=direction?point[d]:point[d]-planes[3*Dim*face+d];
      const double product=planes[3*Dim*face+Dim+d]*offset;
      result.value+=product;magnitude+=Kokkos::abs(product);
      coefficient_error+=planes[3*Dim*face+2*Dim+d]*Kokkos::abs(offset);
    }
    // Bound the normal construction and dot-product arithmetic separately.
    // This arithmetic guard is unrelated to the physical entity tolerance.
    result.error=16*2.2204460492503131e-16*magnitude+2*coefficient_error;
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

  // Repair a stale starting parent through its immediate face adjacency.
  // Unlike the old area test, localization uses the actual physical point.
  // This is initialization only; the traversal never performs this scan.
  OMEGA_H_DEVICE Location initial_location(int& carrier,const o::Vector<Dim>& point) const {
    auto location=entities.locate(carrier,point);
    if(location.dim>=0)return location;
    const auto& up=incident[Dim-1];
    for(int v=0;v<=Dim;++v){
      const int face=opposite_facets[(Dim+1)*carrier+v];
      for(int a=up.a2ab[face];a<up.a2ab[face+1];++a){
        const int candidate=up.ab2b[a];if(candidate==carrier)continue;
        location=entities.locate(candidate,point);
        if(location.dim>=0){carrier=candidate;return location;}
      }
    }
    return {};
  }

  // Called only for a confirmed topological crossing. Constraints not incident
  // on that entity are already strictly inside; only its tangent cone matters.
  // 1 enters or is tangent, -1 leaves, 0 is an unresolved orientation.
  OMEGA_H_DEVICE int entering_cone(int cell,Location crossing,
      const o::Vector<Dim>& displacement) const {
    bool ambiguous=false;
    for(int v=0;v<=Dim;++v){
      const int face=opposite_facets[(Dim+1)*cell+v];
      if(!facet_contains(face,crossing))continue;
      const int sign=inward_signs[(Dim+1)*cell+v];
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
    const auto& up=incident[Dim-1];
    const int first=up.a2ab[face],last=up.a2ab[face+1];
    if(last-first<1||last-first>2)return -2;
    int next=-1;bool found=false;
    for(int a=first;a<last;++a){const int cell=up.ab2b[a];if(cell==incoming)found=true;else next=cell;}
    return found?next:-2;
  }

  OMEGA_H_DEVICE bool on_domain_boundary(Location location) const {
    if(location.dim<0||location.dim>=Dim)return false;
    const auto& adjacency=incident[location.dim];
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

}}} // namespace pumipic::detail::entity
#endif
