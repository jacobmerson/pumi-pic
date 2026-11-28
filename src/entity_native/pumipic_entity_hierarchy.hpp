#ifndef PUMIPIC_ENTITY_NATIVE_HIERARCHY_HPP
#define PUMIPIC_ENTITY_NATIVE_HIERARCHY_HPP

#include "pumipic_entity_bounds.hpp"
#include <Omega_h_mesh.hpp>
#include <Omega_h_for.hpp>
#include <Omega_h_array_ops.hpp>
#include <Omega_h_shape.hpp>
#include <array>
#include <ppAssert.h>

namespace pumipic { namespace entity_native { namespace proof {
namespace o=Omega_h;

// This cache certifies geometric cover/locality conditions. A flight must
// additionally certify its distance widths, feasible-cell collar and query
// clearance. In particular this is not a nonincident-sheet clearance test.
struct Hierarchy {
  o::Few<o::Reals,3> inner,outer,subtree;
  o::Reals diameter,altitude;
  o::Few<double,3> distance_error;
  bool geometric_valid=false;
};

KOKKOS_INLINE_FUNCTION double inflated(double inner,double error) {
  return (Interval(inner)+Interval(2)*Interval(error)).hi;
}
KOKKOS_INLINE_FUNCTION double ambient_cover(double first,double second,
    double diameter,double first_height,double second_height) {
  const auto sum=Interval(first)+Interval(second);
  return minimum(Interval(first)+Interval(diameter)*sum/Interval(second_height),
      Interval(second)+Interval(diameter)*sum/Interval(first_height)).hi;
}

// Graded ambient covers from the report: face-pair -> edge, edge-pair ->
// vertex AND mixed face-edge -> vertex. Shared MAX precedes each dependent
// stage; final pruning uses descendant OUTER radii.
inline Hierarchy build_hierarchy(o::Mesh& mesh,o::Reals face_inner,
    const std::array<double,3>& error) {
  PS_ALWAYS_ASSERT(mesh.dim()==3&&face_inner.size()==mesh.nents(2));
  Hierarchy result;
  for(int d=0;d<3;++d){
    PS_ALWAYS_ASSERT(error[d]>=0&&Kokkos::isfinite(error[d]));
    result.distance_error[d]=error[d];
  }
  const auto coords=mesh.coords();const auto cells=mesh.ask_elem_verts();
  const auto cell_faces=mesh.ask_down(3,2).ab2b;
  const auto cell_edges=mesh.ask_down(3,1).ab2b;
  const auto edge_vertices=mesh.ask_verts_of(1);
  const auto edge_cells=mesh.ask_up(1,3),vertex_cells=mesh.ask_up(0,3);
  o::Write<double> diameters(mesh.nelems()),altitudes(4*mesh.nelems());
  o::Write<int> valid(mesh.nelems());
  o::parallel_for(mesh.nelems(),OMEGA_H_LAMBDA(int cell){
    o::Vector<3> points[4];
    for(int v=0;v<4;++v)points[v]=o::get_vector<3>(coords,cells[4*cell+v]);
    const auto bounds=tetrahedron_bounds(points);
    valid[cell]=bounds.valid;diameters[cell]=bounds.diameter;
    for(int v=0;v<4;++v)altitudes[4*cell+v]=bounds.altitude[v];
  },"entity_proof_cell_bounds");
  result.diameter=diameters;result.altitude=altitudes;
  if(o::get_min(mesh.comm(),o::Read<int>(valid))!=1)return result;
  o::Write<int> face_valid(mesh.nents(2));
  o::parallel_for(face_valid.size(),OMEGA_H_LAMBDA(int face){
    face_valid[face]=face_inner[face]>0&&Kokkos::isfinite(face_inner[face]);
  },"entity_proof_face_inputs");
  if(o::get_min(mesh.comm(),o::Read<int>(face_valid))!=1)return result;
  result.inner[2]=mesh.sync_array(2,mesh.reduce_array(2,face_inner,1,OMEGA_H_MAX),1);
  o::Write<double> face_outer(mesh.nents(2));
  const auto faces=result.inner[2];const double ef=error[2];
  o::parallel_for(face_outer.size(),OMEGA_H_LAMBDA(int face){
    face_outer[face]=inflated(faces[face],ef);
  },"entity_proof_face_outer");
  result.outer[2]=face_outer;

  o::Write<double> edge_inner(mesh.nents(1));
  o::parallel_for(edge_inner.size(),OMEGA_H_LAMBDA(int edge){
    double radius=0;
    for(int a=edge_cells.a2ab[edge];a<edge_cells.a2ab[edge+1];++a){
      const int cell=edge_cells.ab2b[a];int other[2],count=0;
      for(int v=0;v<4;++v)if(cells[4*cell+v]!=edge_vertices[2*edge]&&
          cells[4*cell+v]!=edge_vertices[2*edge+1])other[count++]=v;
      const int f0=cell_faces[4*cell+o::simplex_opposite_template(3,0,other[0])];
      const int f1=cell_faces[4*cell+o::simplex_opposite_template(3,0,other[1])];
      radius=Kokkos::max(radius,ambient_cover(face_outer[f0],face_outer[f1],
          diameters[cell],altitudes[4*cell+other[0]],altitudes[4*cell+other[1]]));
    }
    edge_inner[edge]=radius;
  },"entity_proof_edge_covers");
  result.inner[1]=mesh.sync_array(1,mesh.reduce_array(1,o::Reals(edge_inner),1,OMEGA_H_MAX),1);
  o::Write<double> edge_outer(mesh.nents(1));
  const auto edges=result.inner[1];const double ee=error[1];
  o::parallel_for(edge_outer.size(),OMEGA_H_LAMBDA(int edge){edge_outer[edge]=inflated(edges[edge],ee);},"entity_proof_edge_outer");
  result.outer[1]=edge_outer;

  o::Write<double> vertex_inner(mesh.nverts());
  o::parallel_for(vertex_inner.size(),OMEGA_H_LAMBDA(int vertex){
    double radius=0;
    for(int a=vertex_cells.a2ab[vertex];a<vertex_cells.a2ab[vertex+1];++a){
      const int cell=vertex_cells.ab2b[a];int edges_at[3],opposites[3],count=0;
      double lengths[3];
      for(int local=0;local<6;++local){
        const int v0=o::simplex_down_template(3,1,local,0),v1=o::simplex_down_template(3,1,local,1);
        if(cells[4*cell+v0]!=vertex&&cells[4*cell+v1]!=vertex)continue;
        const int edge=cell_edges[6*cell+local];
        edges_at[count]=edge;opposites[count]=cells[4*cell+v0]==vertex?v1:v0;
        lengths[count]=norm(difference<3>(o::get_vector<3>(coords,edge_vertices[2*edge]),
            o::get_vector<3>(coords,edge_vertices[2*edge+1]))).hi;++count;
      }
      for(int i=0;i<3;++i){
        const double r0=edge_outer[edges_at[i]],h0=altitudes[4*cell+opposites[i]];
        // Mixed pair: edge (vertex,a) and face opposite a meet only at vertex.
        const int face=cell_faces[4*cell+o::simplex_opposite_template(3,0,opposites[i])];
        const auto mixed=Interval(r0)+Interval(lengths[i])*(Interval(r0)+Interval(face_outer[face]))/Interval(h0);
        radius=Kokkos::max(radius,mixed.hi);
        for(int j=i+1;j<3;++j){
          const double r1=edge_outer[edges_at[j]],h1=altitudes[4*cell+opposites[j]];
          const auto sum=Interval(r0)+Interval(r1);
          const auto cover=minimum(Interval(r0)+Interval(lengths[i])*sum/Interval(h0),
              Interval(r1)+Interval(lengths[j])*sum/Interval(h1));
          radius=Kokkos::max(radius,cover.hi);
        }
      }
    }
    vertex_inner[vertex]=radius;
  },"entity_proof_vertex_covers");
  result.inner[0]=mesh.sync_array(0,mesh.reduce_array(0,o::Reals(vertex_inner),1,OMEGA_H_MAX),1);
  o::Write<double> vertex_outer(mesh.nverts());
  const auto vertices=result.inner[0];const double ev=error[0];
  o::parallel_for(vertex_outer.size(),OMEGA_H_LAMBDA(int v){vertex_outer[v]=inflated(vertices[v],ev);},"entity_proof_vertex_outer");
  result.outer[0]=vertex_outer;result.subtree[0]=vertex_outer;
  for(int dim=1;dim<3;++dim){
    const auto children=mesh.ask_down(dim,dim-1).ab2b;
    const auto own=result.outer[dim],lower=result.subtree[dim-1];
    o::Write<double> subtree(mesh.nents(dim));
    o::parallel_for(subtree.size(),OMEGA_H_LAMBDA(int entity){
      double radius=own[entity];
      for(int i=0;i<=dim;++i)radius=Kokkos::max(radius,lower[children[(dim+1)*entity+i]]);
      subtree[entity]=radius;
    },"entity_proof_pruning_covers");
    result.subtree[dim]=subtree;
  }
  o::parallel_for(mesh.nelems(),OMEGA_H_LAMBDA(int cell){
    double radius=0,height=infinity();
    for(int v=0;v<4;++v){radius=Kokkos::max(radius,vertex_outer[cells[4*cell+v]]);height=Kokkos::min(height,altitudes[4*cell+v]);}
    for(int e=0;e<6;++e)radius=Kokkos::max(radius,edge_outer[cell_edges[6*cell+e]]);
    for(int f=0;f<4;++f)radius=Kokkos::max(radius,face_outer[cell_faces[4*cell+f]]);
    valid[cell]=Kokkos::isfinite(radius)&&(Interval(4)*Interval(radius)).hi<height;
  },"entity_proof_locality");
  result.geometric_valid=o::get_min(mesh.comm(),o::Read<int>(valid))==1;
  return result;
}

}}} // namespace pumipic::entity_native::proof
#endif
