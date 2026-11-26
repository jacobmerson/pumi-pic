#ifndef PUMIPIC_NATIVE_GEOMETRY_TOLERANCES_HPP
#define PUMIPIC_NATIVE_GEOMETRY_TOLERANCES_HPP

#include <Omega_h_mesh.hpp>
#include <Omega_h_for.hpp>
#include <Omega_h_shape.hpp>
#include <ppAssert.h>
#include <array>
#include <limits>

namespace pumipic { namespace detail { namespace native_geometry {
namespace o=Omega_h;

// Boundary entity entries have physical length units. Alpha
// values are dimensionless inputs multiplying neighboring geometric scales.
template<int Dim>
struct EntityTolerances {
  o::Few<o::Reals,Dim> scales,values;
};

template<int Dim>
struct EntitySizeGeometry {
  o::Reals coordinates;
  o::Few<o::LOs,Dim+1> vertices;
  explicit EntitySizeGeometry(o::Mesh& mesh):coordinates(mesh.coords()){
    for(int d=1;d<=Dim;++d)vertices[d]=mesh.ask_verts_of(d);
  }
  OMEGA_H_DEVICE o::Vector<Dim> vertex(int id) const{return o::get_vector<Dim>(coordinates,id);}
  OMEGA_H_DEVICE double altitude(int dimension,int entity,int opposite) const {
    const auto point=vertex(vertices[dimension][(dimension+1)*entity+opposite]);
    o::Few<o::Vector<Dim>,3> other;int n=0;
    for(int v=0;v<=dimension;++v)if(v!=opposite)other[n++]=vertex(vertices[dimension][(dimension+1)*entity+v]);
    if(dimension==1)return o::norm(point-other[0]);
    const auto u=other[1]-other[0],w=point-other[0];
    if(dimension==2){
      if constexpr(Dim==2)return Kokkos::abs(u[0]*w[1]-u[1]*w[0])/o::norm(u);
      else return o::norm(o::cross(u,w))/o::norm(u);
    }
    if constexpr(Dim==3){const auto normal=o::cross(u,other[2]-other[0]);return Kokkos::abs(o::inner_product(normal,w))/o::norm(normal);}
    return 0;
  }
};

// h_e is the minimum of the entity's own altitudes (when it has positive
// dimension) and the normal heights of immediate cofaces above that entity.
// Vertices use incident edge lengths. Reducing across shared copies makes the
// final tolerance independent of which adjacent region/rank evaluates it.
template<int Dim>
EntityTolerances<Dim> neighbor_tolerances(o::Mesh& mesh,const std::array<double,Dim>& alpha){
  PS_ALWAYS_ASSERT(mesh.dim()==Dim);
  const EntitySizeGeometry<Dim> geometry(mesh);
  EntityTolerances<Dim> result;
  for(int d=0;d<Dim;++d){
    PS_ALWAYS_ASSERT(alpha[d]>=0&&Kokkos::isfinite(alpha[d]));
    const auto upward=d<Dim?mesh.ask_up(d,d+1):o::Adj();
    o::Write<double> local(mesh.nents(d));
    o::parallel_for(local.size(),OMEGA_H_LAMBDA(int entity){
      double scale=1.7976931348623157e308;
      if(d>0)for(int v=0;v<=d;++v)scale=Kokkos::min(scale,geometry.altitude(d,entity,v));
      if(d<Dim)for(int a=upward.a2ab[entity];a<upward.a2ab[entity+1];++a){
        const int higher=upward.ab2b[a];
        for(int v=0;v<d+2;++v){
          const int vertex=geometry.vertices[d+1][(d+2)*higher+v];
          bool included=d==0?vertex==entity:false;
          if(d>0)for(int k=0;k<=d;++k)included |= geometry.vertices[d][(d+1)*entity+k]==vertex;
          if(!included)scale=Kokkos::min(scale,geometry.altitude(d+1,higher,v));
        }
      }
      // Imported meshes may retain an isolated vertex not used by any cell.
      // It cannot be reached through a region star and has no length scale.
      if(d==0&&upward.a2ab[entity]==upward.a2ab[entity+1])scale=0;
      else PS_ALWAYS_ASSERT(scale>0&&scale<1.7976931348623157e308&&Kokkos::isfinite(scale));
      local[entity]=scale;
    },"entity_neighbor_scales");
    result.scales[d]=mesh.sync_array(d,mesh.reduce_array(d,o::Reals(local),1,OMEGA_H_MIN),1);
    o::Write<double> values(mesh.nents(d));
    const auto scales=result.scales[d];const double factor=alpha[d];
    o::parallel_for(values.size(),OMEGA_H_LAMBDA(int entity){values[entity]=factor*scales[entity];},"entity_neighbor_tolerances");
    result.values[d]=values;
  }
  return result;
}

}}} // namespace pumipic::detail::entity
#endif
