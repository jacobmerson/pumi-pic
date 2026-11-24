#ifndef PUMIPIC_ENTITY_LOCATION_HPP
#define PUMIPIC_ENTITY_LOCATION_HPP

#include "pumipic_entity_tolerances.hpp"
#include "pumipic_entity_predicates.hpp"
#include <ppAssert.h>
#include <array>

namespace pumipic {
template<int Dim> Omega_h::Reals compute_search_maps_dim(Omega_h::Mesh& mesh);
namespace detail { namespace entity {
namespace o=Omega_h;

struct Location {int id=-1; int dim=-1;};

// Tolerances belong to shared entities, never independently to incident cells.
template<int Dim>
struct EntityGeometry {
  o::Reals coordinates,maps;
  o::Few<o::LOs,Dim+1> cell_entities;
  o::Few<o::LOs,Dim+1> entity_vertices;
  o::Few<o::LOs,Dim+1> children;
  o::Few<o::GOs,Dim+1> global_ids;
  o::Few<o::Reals,Dim+1> tolerances;
  o::Few<o::Reals,Dim+1> subtree_tolerances;
  o::Few<o::LOs,Dim+1> owners;
  o::Reals facet_bands,interior_bands,gradient_norms,boundary_filters;
  o::LOs boundary_error_exponents;
  o::Reals subtree_plane_bands,face_child_bands;

  explicit EntityGeometry(o::Mesh& mesh,const std::array<double,Dim>& tau)
      :coordinates(mesh.coords()),maps(compute_search_maps_dim<Dim>(mesh)) {
    for(int d=0;d<Dim;++d){PS_ALWAYS_ASSERT(tau[d]>=0&&Kokkos::isfinite(tau[d]));tolerances[d]=o::Reals(mesh.nents(d),tau[d]);}
    tolerances[Dim]=o::Reals(mesh.nelems(),0.);
    initialize(mesh);
  }

  EntityGeometry(o::Mesh& mesh,const EntityTolerances<Dim>& cached)
      :coordinates(mesh.coords()),maps(compute_search_maps_dim<Dim>(mesh)),tolerances(cached.values){initialize(mesh);}

  void initialize(o::Mesh& mesh) {
    PS_ALWAYS_ASSERT(mesh.dim()==Dim);
    const auto element_globals=mesh.globals(Dim);
    const auto input_coordinates=coordinates;
    o::parallel_for(coordinates.size(),OMEGA_H_LAMBDA(int i){PS_ALWAYS_ASSERT(bounded::supported(input_coordinates[i]));},"entity_predicate_coordinate_range");
    for(int d=0;d<Dim;++d){const auto tau=tolerances[d];o::parallel_for(tau.size(),OMEGA_H_LAMBDA(int i){PS_ALWAYS_ASSERT(tau[i]>=0&&bounded::supported(tau[i]));},"entity_predicate_tolerance_range");}
    for(int d=0;d<=Dim;++d){
      cell_entities[d]=d==Dim?o::LOs():mesh.ask_down(Dim,d).ab2b;
      entity_vertices[d]=d==0?o::LOs():mesh.ask_verts_of(d);
      global_ids[d]=mesh.globals(d);
      o::Write<int> owner(mesh.nents(d));
      if(d==Dim){o::parallel_for(mesh.nelems(),OMEGA_H_LAMBDA(int e){owner[e]=e;});}
      else{
        const auto upward=mesh.ask_up(d,Dim);
        o::parallel_for(mesh.nents(d),OMEGA_H_LAMBDA(int entity){
          int selected=-1;
          for(int a=upward.a2ab[entity];a<upward.a2ab[entity+1];++a){
            const int e=upward.ab2b[a];
            if(selected==-1 || element_globals[e]<element_globals[selected])selected=e;
          }
          owner[entity]=selected;
        });
      }
      owners[d]=owner;
    }
    subtree_tolerances[0]=tolerances[0];
    for(int d=1;d<=Dim;++d){
      children[d]=d==1?entity_vertices[1]:mesh.ask_down(d,d-1).ab2b;
      const auto down=children[d];const auto own=tolerances[d],lower=subtree_tolerances[d-1];
      o::Write<double> radii(mesh.nents(d));
      o::parallel_for(radii.size(),OMEGA_H_LAMBDA(int entity){
        double tau=own[entity];
        for(int child=0;child<=d;++child)tau=Kokkos::max(tau,lower[down[(d+1)*entity+child]]);
        radii[entity]=tau;
      },"entity_subtree_tolerances");
      subtree_tolerances[d]=radii;
    }
    initialize_boundary_filters(mesh);
    // Barycentric bands are cell-dependent conversions of shared physical tau.
    // Opposite-vertex numbering is derived explicitly from mesh templates.
    o::Write<double> bands((Dim+1)*mesh.nelems()),norms((Dim+1)*mesh.nelems());
    const auto sides=cell_entities[Dim-1];
    o::Write<double> interior(mesh.nelems());
    const auto face_tau=tolerances[Dim-1];const auto affine=maps;
    const auto entity_ids=cell_entities;const auto physical_tolerances=tolerances;
    o::parallel_for(mesh.nelems(),OMEGA_H_LAMBDA(int e){
      constexpr int stride=Dim*(Dim+1)+2;
      double maximum_band=0,max_tau=0;
      for(int d=0;d<Dim;++d){
        const int count=d==0?Dim+1:(d==1?Dim*(Dim+1)/2:Dim+1);
        for(int local=0;local<count;++local)max_tau=Kokkos::max(max_tau,physical_tolerances[d][entity_ids[d][count*e+local]]);
      }
      for(int side=0;side<=Dim;++side){
        int opposite=0;
        for(int v=0;v<=Dim;++v){
          bool included=false;
          for(int k=0;k<Dim;++k)included |= o::simplex_down_template(Dim,Dim-1,side,k)==v;
          if(!included)opposite=v;
        }
        double norm2=0;
        for(int d=0;d<Dim;++d){
          double gradient=0;
          if(opposite)gradient=affine[stride*e+(opposite-1)*Dim+d];
          else for(int r=0;r<Dim;++r)gradient-=affine[stride*e+r*Dim+d];
          norm2+=gradient*gradient;
        }
        const double norm=Kokkos::sqrt(norm2);norms[(Dim+1)*e+opposite]=norm;
        bands[(Dim+1)*e+opposite]=face_tau[sides[(Dim+1)*e+side]]*norm;
        maximum_band=Kokkos::max(maximum_band,max_tau*norm);
      }
      interior[e]=maximum_band;
    });
    facet_bands=bands;interior_bands=interior;gradient_norms=norms;
  }

  // Cache shared geometry and its construction bounds once. The fast query
  // evaluates linear forms; uncertain answers still use original coordinates.
  static constexpr int filter_stride=Dim==2?8:22;
  OMEGA_H_DEVICE static double scaled_norm_upper(bounded::Ball norm2,double tau){
    if(tau==0)return 0;
    const double inf=Kokkos::Experimental::infinity_v<double>;
    const double upper=Kokkos::nextafter(norm2.value+norm2.error,inf);
    return Kokkos::nextafter(tau*Kokkos::nextafter(Kokkos::sqrt(Kokkos::max(0.,upper)),inf),inf);
  }
  void initialize_boundary_filters(o::Mesh& mesh){
    o::Write<double> filters(filter_stride*mesh.nents(Dim-1));
    o::Write<int> exponents(Dim==2?mesh.nents(1):0);
    const auto vertices=entity_vertices[Dim-1];const auto coords=coordinates;
    const auto tau=tolerances[Dim-1];
    const auto subtree_tau=subtree_tolerances[Dim-1];
    const auto face_edges=Dim==3?children[2]:o::LOs();
    const auto edge_tau=subtree_tolerances[1];
    o::Write<double> subtree_bands(mesh.nents(Dim-1)),child_bands(Dim==3?3*mesh.nents(2):0);
    o::parallel_for(mesh.nents(Dim-1),OMEGA_H_LAMBDA(int id){
      (void)filters;(void)exponents; // Capture before NVCC constexpr branches.
      (void)face_edges;(void)edge_tau;(void)child_bands;
      using B=bounded::Ball;
      const auto a=o::get_vector<Dim>(coords,vertices[Dim*id]);
      const auto b=o::get_vector<Dim>(coords,vertices[Dim*id+1]);
      const auto u=bounded::difference<B,Dim>(b,a);B norm2;
      const int base=filter_stride*id;
      if constexpr(Dim==2){
        norm2=bounded::dot(u,u);
        for(int d=0;d<2;++d){filters[base+d]=u[d].value;filters[base+2+d]=(4*u[d].error+0x1p-46*Kokkos::abs(u[d].value))*(1+0x1p-48);}
      }else{
        const auto c=o::get_vector<Dim>(coords,vertices[Dim*id+2]);
        const auto v=bounded::difference<B,Dim>(c,a),normal=bounded::cross(u,v);
        const auto s=bounded::cross(v,normal),t=bounded::cross(normal,u);
        norm2=bounded::dot(normal,normal);
        for(int d=0;d<3;++d){
          const B coefficients[3]={normal[d],s[d],t[d]};
          for(int k=0;k<3;++k){const auto f=coefficients[k];filters[base+6*k+d]=f.value;filters[base+6*k+3+d]=(4*f.error+0x1p-46*Kokkos::abs(f.value))*(1+0x1p-48);}
        }
        bounded::Vector<B,3> gradients[3];
        for(int d=0;d<3;++d){gradients[0][d]=B()-s[d]-t[d];gradients[1][d]=s[d];gradients[2][d]=t[d];}
        for(int edge=0;edge<3;++edge){
          int opposite=0;
          while(opposite==o::simplex_down_template(2,1,edge,0)||opposite==o::simplex_down_template(2,1,edge,1))++opposite;
          child_bands[3*id+edge]=scaled_norm_upper(bounded::dot(gradients[opposite],gradients[opposite]),edge_tau[face_edges[3*id+edge]]);
        }
      }
      subtree_bands[id]=scaled_norm_upper(norm2,subtree_tau[id]);
      filters[base+filter_stride-4]=norm2.value;filters[base+filter_stride-3]=norm2.error;
      if constexpr(Dim==2){
        exponents[id]=Kokkos::max(bounded::binary_exponent(filters[base+2]),bounded::binary_exponent(filters[base+3]));
        // Only a lower norm bound is needed to certify a segment projection.
        filters[base+5]=Kokkos::nextafter(norm2.value-norm2.error,-Kokkos::Experimental::infinity_v<double>);
      }
      // Outward-rounded interval for tau*|normal| (or tau*|edge| in 2D).
      // This is an arithmetic certificate; tau itself is unchanged.
      double lower=0,upper=0;
      if(tau[id]>0){
        const double inf=Kokkos::Experimental::infinity_v<double>;
        const double lo=Kokkos::max(0.,Kokkos::nextafter(norm2.value-norm2.error,-inf));
        const double hi=Kokkos::nextafter(norm2.value+norm2.error,inf);
        lower=Kokkos::max(0.,Kokkos::nextafter(tau[id]*Kokkos::max(0.,Kokkos::nextafter(Kokkos::sqrt(lo),-inf)),-inf));
        upper=Kokkos::nextafter(tau[id]*Kokkos::nextafter(Kokkos::sqrt(hi),inf),inf);
      }
      filters[base+filter_stride-2]=lower;filters[base+filter_stride-1]=upper;
    },"entity_boundary_filter_cache");boundary_filters=filters;boundary_error_exponents=exponents;
    subtree_plane_bands=subtree_bands;face_child_bands=child_bands;
  }
  KOKKOS_FORCEINLINE_FUNCTION bounded::Ball filter_dot(int id,int offset,const o::Vector<Dim>& delta)const{
    double value=0,error=0;const int base=filter_stride*id+offset;
    for(int d=0;d<Dim;++d){value+=boundary_filters[base+d]*delta[d];error+=boundary_filters[base+Dim+d]*Kokkos::abs(delta[d]);}
    // Cached weights include coefficient error and a 64-epsilon allowance
    // for subtraction, products, sums, and rounding of this positive bound.
    return {value,error};
  }
  OMEGA_H_DEVICE bool boundary_within(int id,const o::Vector<Dim>& x)const{
    using B=bounded::Ball;
    const int base=filter_stride*id;const auto a=vertex(entity_vertices[Dim-1][Dim*id]);
    const auto delta=x-a;B plane;
#if defined(__CUDA_ARCH__)
    if constexpr(Dim==2){
      // Integer exponents avoid extra FP64 sums on the CUDA common path.
      const int result=bounded::segment_gap_filter(delta,boundary_filters[base],boundary_filters[base+1],
          boundary_filters[base+6],boundary_filters[base+7],boundary_filters[base+5],boundary_error_exponents[id]);
      if(result>=0)return result==1;
    }
#endif
    if constexpr(Dim==2){o::Vector<Dim> rotated;rotated[0]=delta[1];rotated[1]=-delta[0];plane=filter_dot(id,0,rotated);}
    else plane=filter_dot(id,0,delta);
    const B absolute(Kokkos::abs(plane.value),plane.error);
    if(bounded::sign(absolute-B(boundary_filters[base+filter_stride-1]))==1)return false;
    const int within_plane=bounded::sign(absolute-B(boundary_filters[base+filter_stride-2]));
    if(within_plane==-1||within_plane==0){
      const B norm2=Dim==2?B(boundary_filters[base+5]):
          B(boundary_filters[base+filter_stride-4],boundary_filters[base+filter_stride-3]);
      const auto s=filter_dot(id,Dim==2?0:6,delta);const auto t=Dim==2?norm2-s:filter_dot(id,12,delta);
      const int ss=bounded::sign(s),st=bounded::sign(t);
      bool inside=ss!=2&&st!=2&&ss>=0&&st>=0;
      if constexpr(Dim==3){const int r=bounded::sign(norm2-s-t);inside &= r!=2&&r>=0;}
      if(inside)return true;
    }
    const auto b=vertex(entity_vertices[Dim-1][Dim*id+1]);
    if constexpr(Dim==2)return bounded::exact_within<1,Dim>(x,a,b,x,tolerances[1][id]);
    else return bounded::exact_within<2,Dim>(x,a,b,vertex(entity_vertices[2][3*id+2]),tolerances[2][id]);
  }
  OMEGA_H_DEVICE bool edge_within(int id,const o::Vector<Dim>& x,double tau)const{
    if constexpr(Dim==2)return boundary_within(id,x);
    else return bounded::within<1,Dim>(x,vertex(entity_vertices[1][2*id]),vertex(entity_vertices[1][2*id+1]),x,tau);
  }

  OMEGA_H_DEVICE o::Vector<Dim> vertex(int id) const {
    return o::get_vector<Dim>(coordinates,id);
  }
  OMEGA_H_DEVICE bool better(int d,int id,int selected) const {
    return selected<0 || global_ids[d][id]<global_ids[d][selected];
  }
  OMEGA_H_DEVICE Location prefer(Location current,Location candidate) const {
    if(candidate.dim<0)return current;
    if(current.dim<0||candidate.dim<current.dim||
        (candidate.dim==current.dim&&better(candidate.dim,candidate.id,current.id)))return candidate;
    return current;
  }

  // A necessary distance test for an entire facet subtree, not just the
  // facet's own band. A vertex may legitimately have a larger tolerance than
  // an incident edge; such a vertex must remain reachable through that edge.
  OMEGA_H_DEVICE bool facet_subtree_candidate(int facet,const o::Vector<Dim>& x)const{
    const auto delta=x-vertex(entity_vertices[Dim-1][Dim*facet]);
    bounded::Ball value;
    if constexpr(Dim==2){o::Vector<Dim> rotated;rotated[0]=delta[1];rotated[1]=-delta[0];value=filter_dot(facet,0,rotated);}
    else value=filter_dot(facet,0,delta);
    return !(Kokkos::abs(value.value)>subtree_plane_bands[facet]+value.error);
  }

  OMEGA_H_DEVICE bool vertex_within(int id,const o::Vector<Dim>& x)const{
    const auto a=vertex(id);const double tau=tolerances[0][id];
    // Reject outside the vertex's bounding box before any squared-distance
    // arithmetic. The inflated radius covers rounding of the subtraction and
    // bound multiplication for the supported finite, normal operand range.
    const double bound=tau*(1+0x1p-50);
    for(int d=0;d<Dim;++d)if(Kokkos::abs(x[d]-a[d])>bound)return false;
    return bounded::within<0,Dim>(x,a,a,a,tau);
  }

  // Compile-time recursion follows downward adjacency only. A known entity
  // needs no test against itself. For a possible child, descend first and
  // test its own physical band only if no lower-dimensional entity qualifies.
  // This deliberately never searches nonincident entities in a containing cell.
  template<int EntityDim>
  OMEGA_H_DEVICE Location descend(int id,const o::Vector<Dim>& x,bool known=true)const{
    static_assert(EntityDim>=0&&EntityDim<=Dim,"invalid entity dimension");
    if constexpr(EntityDim==0){
      return known||vertex_within(id,x)?Location{id,0}:Location{};
    }else{
      Location best;
      if constexpr(EntityDim==1){
        for(int local=0;local<2;++local)best=prefer(best,descend<0>(children[1][2*id+local],x,false));
      }else if constexpr(EntityDim==Dim){
        for(int local=0;local<=Dim;++local){
          const int child=children[Dim][(Dim+1)*id+local];
          if(facet_subtree_candidate(child,x))best=prefer(best,descend<Dim-1>(child,x,false));
        }
      }else{
        static_assert(Dim==3&&EntityDim==2,"unexpected embedded entity");
        using B=bounded::Ball;
        const auto delta=x-vertex(entity_vertices[2][3*id]);
        const B s=filter_dot(id,6,delta),t=filter_dot(id,12,delta);
        const int base=filter_stride*id;
        const B norm2(boundary_filters[base+filter_stride-4],boundary_filters[base+filter_stride-3]);
        const B numerator[3]={norm2-s-t,s,t};
        for(int local=0;local<3;++local){
          const int child=children[2][3*id+local];
          int opposite=0;
          while(opposite==o::simplex_down_template(2,1,local,0)||opposite==o::simplex_down_template(2,1,local,1))++opposite;
          const B value=numerator[opposite];
          if(!(Kokkos::abs(value.value)>face_child_bands[3*id+local]+value.error))best=prefer(best,descend<1>(child,x,false));
        }
      }
      if(best.dim>=0)return best;
      if(known)return {id,EntityDim};
      if constexpr(EntityDim==1)return edge_within(id,x,tolerances[1][id])?Location{id,1}:Location{};
      else if constexpr(EntityDim==2&&Dim==3)return boundary_within(id,x)?Location{id,2}:Location{};
      else{
        const int first=(Dim+1)*id;
        const auto a=vertex(cell_entities[0][first]),b=vertex(cell_entities[0][first+1]),c=vertex(cell_entities[0][first+2]);
        const auto d=vertex(cell_entities[0][first+(Dim==3?3:0)]);
        return bounded::inside<Dim>(x,a,b,c,d)?Location{id,Dim}:Location{};
      }
    }
  }

  OMEGA_H_DEVICE Location locate(int element,const o::Vector<Dim>& x) const {
    if(element<0)return {};
    for(int d=0;d<Dim;++d)if(!Kokkos::isfinite(x[d]))return {};
    constexpr int stride=Dim*(Dim+1)+2;
    double lambda[Dim+1];lambda[0]=1;
    const double greatest_band=interior_bands[element];
    const double condition=maps[stride*element+Dim*(Dim+1)+1];
    double coordinate_scale=0;
    for(int d=0;d<Dim;++d)coordinate_scale=Kokkos::max(coordinate_scale,Kokkos::abs(x[d])+Kokkos::abs(maps[stride*element+Dim*Dim+d]));
    const double arithmetic_guard=condition>0&&condition<1e6?
        128*2.2204460492503131e-16*condition*(1+maps[stride*element+Dim*(Dim+1)]*coordinate_scale):1.7976931348623157e308;
    if(!Kokkos::isfinite(greatest_band))return {};
    bool clear_interior=true;
    for(int v=1;v<=Dim;++v){
      lambda[v]=0;
      for(int d=0;d<Dim;++d)lambda[v]+=maps[stride*element+(v-1)*Dim+d]*
          (x[d]-maps[stride*element+Dim*Dim+d]);
      lambda[0]-=lambda[v];
    }
    for(int v=0;v<=Dim;++v){
      // Every candidate entity lies on this cell's closed halfspaces. A large
      // certified violation excludes all bounded candidates before vertex reads.
      if(lambda[v]<-greatest_band-arithmetic_guard)return {};
      clear_interior &= lambda[v]>greatest_band+arithmetic_guard;
    }
    if(clear_interior)return {element,Dim};
    for(int d=0;d<Dim;++d)PS_ALWAYS_ASSERT(bounded::supported(x[d]));
    // Every entity-specific barycentric distance gate is bounded by
    // greatest_band. A vertex needs Dim near-zero coordinates; an edge
    // needs Dim-1. Count only after the clear-interior return. Using the
    // negated exclusion comparison keeps nonfinite arithmetic conservative.
    int near_faces=0;
    for(int v=0;v<=Dim;++v)
      near_faces += !(Kokkos::abs(lambda[v])>greatest_band+arithmetic_guard);
    int selected=-1;
    if(near_faces>=Dim)for(int v=0;v<=Dim;++v){
      const int id=cell_entities[0][(Dim+1)*element+v];const double tau=tolerances[0][id];
      bool candidate=true;
      for(int k=0;k<=Dim;++k)if(k!=v && Kokkos::abs(lambda[k])>tau*gradient_norms[(Dim+1)*element+k]+arithmetic_guard)candidate=false;
      if(candidate && bounded::within<0,Dim>(x,vertex(id),vertex(id),vertex(id),tau) && better(0,id,selected))selected=id;
    }
    if(selected>=0)return {selected,0};
    constexpr int edges=Dim*(Dim+1)/2;
    if(near_faces>=Dim-1)for(int edge=0;edge<edges;++edge){
      const int id=cell_entities[1][edges*element+edge];const double tau=tolerances[1][id];
      bool candidate=true;
      for(int k=0;k<=Dim;++k){
        const bool on_edge=k==o::simplex_down_template(Dim,1,edge,0)||k==o::simplex_down_template(Dim,1,edge,1);
        if(!on_edge&&Kokkos::abs(lambda[k])>tau*gradient_norms[(Dim+1)*element+k]+arithmetic_guard)candidate=false;
      }
      if(candidate && edge_within(id,x,tau) &&
          better(1,id,selected))selected=id;
    }
    if(selected>=0)return {selected,1};
    if constexpr(Dim==3){
      for(int face=0;face<4;++face){
        const int id=cell_entities[2][4*element+face];
        int opposite=0;
        for(int v=0;v<4;++v){
          bool included=false;
          for(int k=0;k<3;++k)included |= o::simplex_down_template(3,2,face,k)==v;
          if(!included)opposite=v;
        }
        if(Kokkos::abs(lambda[opposite])>facet_bands[4*element+opposite]+arithmetic_guard)continue;
        if(boundary_within(id,x)&&better(2,id,selected))selected=id;
      }
      if(selected>=0)return {selected,2};
    }
    const int first=(Dim+1)*element;
    const auto a=vertex(cell_entities[0][first]),b=vertex(cell_entities[0][first+1]),c=vertex(cell_entities[0][first+2]);
    const auto d=vertex(cell_entities[0][first+(Dim==3?3:0)]);
    return bounded::inside<Dim>(x,a,b,c,d)?Location{element,Dim}:Location{};
  }
  OMEGA_H_DEVICE int owning_element(Location location) const {
    if(location.dim<0)return -1;
    return owners[location.dim][location.id];
  }
};

}}} // namespace pumipic::detail::entity
#endif
