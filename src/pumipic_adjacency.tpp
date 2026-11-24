#ifndef PUMIPIC_ADJACENCY_NEW_HPP
#define PUMIPIC_ADJACENCY_NEW_HPP
#include <Omega_h_array.hpp>
#include <Omega_h_defines.hpp>
#include <Omega_h_macros.h>
#include <iostream>
#include "Omega_h_for.hpp"
#include "Omega_h_adj.hpp"
#include "Omega_h_element.hpp"
#include "Omega_h_shape.hpp"

#include <particle_structs.hpp>

#include "pumipic_utils.hpp"
#include "pumipic_constants.hpp"
#include "pumipic_kktypes.hpp"
#include "pumipic_profiling.hpp"
#include "pumipic_adjacency.hpp"
#include "pumipic_native_search_storage.hpp"
#include "pumipic_entity_event.hpp"

namespace o = Omega_h;
namespace ps = particle_structs;

namespace pumipic {
  // Cached affine coordinates are an interior fast path. Near entities and
  // poorly conditioned cells still use the original predicates and recovery.
  template <int Dim>
  o::Reals compute_search_maps_dim(o::Mesh& mesh) {
    constexpr int stride = Dim*(Dim+1)+2;
    const auto vertices = mesh.ask_elem_verts();
    const auto coordinates = mesh.coords();
    o::Write<o::Real> maps(stride*mesh.nelems(),"search_affine_maps");
    o::parallel_for(mesh.nelems(), OMEGA_H_LAMBDA(int e) {
      const auto points = o::gather_vectors<Dim+1,Dim>(coordinates,
          o::gather_verts<Dim+1>(vertices,e));
      o::Matrix<Dim,Dim> basis;
      for (int c=0;c<Dim;++c) basis[c] = points[c+1]-points[0];
      const auto inverse = o::invert(basis);
      o::Real basis_norm=0, inverse_norm=0;
      for (int r=0;r<Dim;++r) {
        o::Real a=0,b=0;
        for (int c=0;c<Dim;++c) {
          a += Kokkos::abs(basis[c][r]);
          b += Kokkos::abs(inverse[c][r]);
          maps[stride*e+r*Dim+c] = inverse[c][r];
        }
        basis_norm = Kokkos::max(basis_norm,a);
        inverse_norm = Kokkos::max(inverse_norm,b);
        maps[stride*e+Dim*Dim+r] = points[0][r];
      }
      maps[stride*e+Dim*(Dim+1)] = inverse_norm;
      maps[stride*e+Dim*(Dim+1)+1] = basis_norm*inverse_norm;
    },"search_compute_affine_maps");
    return maps;
  }

  inline o::Reals compute_search_maps(o::Mesh& mesh) {
    return mesh.dim()==2 ? compute_search_maps_dim<2>(mesh) : compute_search_maps_dim<3>(mesh);
  }

  template <int Dim>
  OMEGA_H_DEVICE int search_map_location(const o::Reals& maps, int element,
      const o::Vector<Dim>& point) {
    if (!maps.size()) return 0;
    constexpr int stride = Dim*(Dim+1)+2;
    const auto condition = maps[stride*element+Dim*(Dim+1)+1];
    if (!(condition > 0 && condition < 1e6)) return 0;
    o::Vector<Dim> delta;
    o::Real coordinate_scale=0;
    for (int d=0;d<Dim;++d) {
      const auto anchor = maps[stride*element+Dim*Dim+d];
      delta[d] = point[d]-anchor;
      coordinate_scale = Kokkos::max(coordinate_scale,Kokkos::abs(point[d])+Kokkos::abs(anchor));
    }
    // This margin only selects the fast path; it does not change tolerances
    // used to classify particles near a face, edge, or vertex.
    const auto margin = 1e-6 + 128*2.2204460492503131e-16*condition*
        (1+maps[stride*element+Dim*(Dim+1)]*coordinate_scale);
    o::Real first=1;
    bool interior=true;
    for (int r=0;r<Dim;++r) {
      o::Real coordinate=0;
      for (int c=0;c<Dim;++c) coordinate += maps[stride*element+r*Dim+c]*delta[c];
      if (coordinate < -margin) return -1;
      if (!(coordinate > margin)) interior=false;
      first -= coordinate;
    }
    if (first < -margin) return -1;
    return interior && first > margin ? 1 : 0;
  }

  template <int Dim>
  OMEGA_H_DEVICE bool strictly_inside_search_map(const o::Reals& maps, int element,
      const o::Vector<Dim>& point) {
    return search_map_location(maps,element,point) == 1;
  }

  OMEGA_H_DEVICE void barycentric_tri(
    const o::Real parentArea,
    const o::Matrix<TriDim, TriVerts> &faceCoords,
    const o::Vector<TriDim> &pos,
    o::Vector<TriVerts> &bcc) {
    for(int i=0; i<3; i++) {
      const auto kIdx = simplex_down_template(o::FACE, o::EDGE, i, 0);
      const auto lIdx = simplex_down_template(o::FACE, o::EDGE, i, 1);
      const auto kxy = faceCoords[kIdx];
      const auto lxy = faceCoords[lIdx];
      o::Few<o::Vector<2>, 2> tri;
      tri[0] = lxy - kxy;
      tri[1] = pos - kxy;
      const auto area = o::triangle_area_from_basis(tri);
      bcc[i] = area/parentArea;
    }
  }

  OMEGA_H_DEVICE bool barycentric_tet(
    const o::Real parentVol,
    const Omega_h::Matrix<DIM, 4> &mat,
    const Omega_h::Vector<DIM> &pos,
    Omega_h::Vector<4> &bcc) {
  for(Omega_h::LO i=0; i<4; ++i) 
    bcc[i] = -1;

  Omega_h::Real vals[4];
  Omega_h::Few<Omega_h::Vector<DIM>, 3> abc;
  for(Omega_h::LO iface=0; iface<4; ++iface) {
    get_face_from_face_index_of_tet(mat, iface, abc);
    auto vab = abc[1] - abc[0]; //b - a;
    auto vac = abc[2] - abc[0]; //c - a;
    auto vap = pos - abc[0]; // p - a;
    vals[iface] = o::inner_product(vap, Omega_h::cross(vac, vab)); //ac, ab
  }

  Omega_h::Real inv_vol = 0.0;
  if(parentVol > 0)
    inv_vol = 1.0/parentVol;
  else {
    return 0;
  }
  //bcc[0] for face0 corresp to its opp vtx, so on.
  for(int i=0; i<4; ++i)
    bcc[i] = inv_vol * vals[i];
  return 1; //success
}

  //Check that every particle is within the initial parent element. A particle
  //that fails the check is usually sitting on a shared face with a barycentric
  //coordinate that rounds slightly negative. A particle on a face can head into
  //either of the two elements adjacent to it, so in 3D the element on the side
  //of the destination is picked instead of blindly relocating or deleting it.
  //Particles far from any face of the recorded element, or heading out of the
  //domain over a boundary face, are deleted.
  struct InitialParentResult {o::LO element;bool certified;};

  template<int Dim>
  struct InitialParentSearch {
    o::LOs elm2verts,elmDown,faces2elms_vals,faces2elms_offsets,verts2elems_vals,verts2elems_offsets;
    o::Reals coords,elmArea,search_maps;
    explicit InitialParentSearch(o::Mesh& mesh,o::Reals areas,o::Reals maps)
        :elmArea(areas),search_maps(maps){
      elm2verts=mesh.ask_elem_verts();coords=mesh.coords();elmDown=mesh.ask_down(Dim,Dim-1).ab2b;
      const auto faces=mesh.ask_up(Dim-1,Dim);faces2elms_vals=faces.ab2b;faces2elms_offsets=faces.a2ab;
      const auto vertices=mesh.ask_up(0,Dim);verts2elems_vals=vertices.ab2b;verts2elems_offsets=vertices.a2ab;
    }
    template<typename Origin,typename Target,typename Ids>
    OMEGA_H_DEVICE InitialParentResult operator()(o::LO searchElm,int e,int pid,
        const Origin& x_ps_orig,const Target& x_ps_tgt,const Ids& pids,
        o::Real tol,bool debug=false,int rank=0) const {
      if constexpr(Dim==2){
        auto ptcl = pids(pid);
        OMEGA_H_CHECK(searchElm >= 0);
        if (strictly_inside_search_map<2>(search_maps,searchElm,makeVector2(pid,x_ps_orig))) return {searchElm,true};
        auto elmVerts = o::gather_verts<3>(elm2verts, searchElm);
        const auto elmCoords = o::gather_vectors<3,2>(coords, elmVerts);
        auto ptclOrigin = makeVector2(pid, x_ps_orig);
        Omega_h::Vector<3> faceBcc;
        barycentric_tri(elmArea[searchElm], elmCoords, ptclOrigin, faceBcc);
        if(!all_positive(faceBcc, tol)) {
          if (debug) {
            printInfo("%d Particle not in element! ptcl %d: %d elem %d => %d "
                   "orig %.15f %.15f bcc %.15f %.15f %.15f\n",
                   rank, pid, ptcl, e, searchElm, ptclOrigin[0], ptclOrigin[1],
                   faceBcc[0], faceBcc[1], faceBcc[2]);
            printInfo("Element <%f %f> <%f %f> <%f %f>\n", elmCoords[0][0], elmCoords[0][1],
                   elmCoords[1][0], elmCoords[1][1], elmCoords[2][0], elmCoords[2][1]);
          }
          searchElm = -1;
        }
      }else{
        OMEGA_H_CHECK(searchElm >= 0);
        if (strictly_inside_search_map<3>(search_maps,searchElm,makeVector3(pid,x_ps_orig))) return {searchElm,true};
        auto elmVerts = o::gather_verts<4>(elm2verts, searchElm);
        const auto elmCoords = o::gather_vectors<4,3>(coords, elmVerts);
        auto ptclOrigin = makeVector3(pid, x_ps_orig);
        auto ptclDest = makeVector3(pid, x_ps_tgt);
        Omega_h::Vector<4> bcc;
        barycentric_tet(elmArea[searchElm], elmCoords, ptclOrigin, bcc);
        if(!all_positive(bcc, tol)) {
          const o::LO min_bcc_idx = min_index(bcc, 4);
          //Only recover particles that are essentially on the face with the
          //most negative bcc (round-off); a large violation means the
          //recorded element is genuinely wrong and the particle is deleted
          if (bcc[min_bcc_idx] > -1e-2) { // ~0.17% of the element height
            //A particle on a face can head into either of the two elements
            //adjacent to it, so pick the one the destination lies in
            const auto faces = o::gather_down<4>(elmDown, searchElm);
            const o::LO face = faces[min_bcc_idx];
            const auto first = faces2elms_offsets[face];
            const auto last = faces2elms_offsets[face + 1];
            o::LO otherElm = -1;
            for (o::LO ai = first; ai < last; ++ai)
              if (faces2elms_vals[ai] != searchElm)
                otherElm = faces2elms_vals[ai];
            //signed distance of the destination from the face plane in the
            //same winding as barycentric_tet (negative = beyond the face)
            Omega_h::Few<Omega_h::Vector<DIM>, 3> abc;
            get_face_from_face_index_of_tet(elmCoords, min_bcc_idx, abc);
            const auto vab = abc[1] - abc[0];
            const auto vac = abc[2] - abc[0];
            const o::Real destSide = o::inner_product(ptclDest - abc[0],
                                                      o::cross(vac, vab));
            const o::Real originSide = bcc[min_bcc_idx] * elmArea[searchElm];
            if (destSide < 0) {
              if (otherElm != -1) {
                //heading into the adjacent element
                searchElm = otherElm;
              } else if (destSide < originSide) {
                //heading out of the domain over the boundary face
                searchElm = -1;
              }
              //else: zero-length move or heading back in over the boundary
              //face; keep the recorded element
            }
            //else: heading into the recorded element; keep it
          } else {
            //The recorded element is genuinely wrong: a near-edge crossing
            //in an earlier trace sent the particle to a wrong element where
            //no exit face was found. Before giving up on the particle, look
            //for the element containing the origin among the elements
            //sharing a vertex with the recorded element (the true element
            //is an edge neighbour of the element the trace stopped in).
            o::LO foundElm = -1;
            for (int vi = 0; vi < 4 && foundElm == -1; ++vi) {
              const o::LO v = elmVerts[vi];
              const auto first = verts2elems_offsets[v];
              const auto last = verts2elems_offsets[v + 1];
              for (o::LO ai = first; ai < last; ++ai) {
                const o::LO cand = verts2elems_vals[ai];
                if (cand == searchElm)
                  continue;
                const auto candVerts = o::gather_verts<4>(elm2verts, cand);
                const auto candCoords =
                    o::gather_vectors<4,3>(coords, candVerts);
                Omega_h::Vector<4> candBcc;
                if (barycentric_tet(elmArea[cand], candCoords, ptclOrigin,
                                    candBcc) &&
                    all_positive(candBcc, tol))
                  foundElm = cand;
              }
            }
            if (foundElm != -1) {
              searchElm = foundElm;
            } else {
              searchElm = -1;
            }
          }
        }
      }
      return {searchElm,false};
    }
  };

  template <int Dim, class Backend, typename Origin, typename SegmentInt, typename Target, typename Integer>
  o::LO check_initial_parents_dim(o::Mesh mesh, Backend* ptcls,
                              Origin x_ps_orig, Target x_ps_tgt, SegmentInt pids,
                              Integer elem_ids, Integer ptcl_done,
                              o::Reals elmArea, const o::Real& tol, bool debug = false,
                              o::Reals search_maps = {},
                              Integer initialized_next = {}) {
    detail::require_particle_field(ptcls,x_ps_orig);
    detail::require_particle_field(ptcls,x_ps_tgt);
    detail::require_particle_field(ptcls,pids);
    detail::require_particle_field(ptcls,elem_ids);
    detail::require_particle_field(ptcls,ptcl_done);
    detail::require_particle_field(ptcls,initialized_next,true);
    const InitialParentSearch<Dim> check(mesh,elmArea,search_maps);
    int rank;MPI_Comm_rank(mesh.comm()->get_impl(),&rank);
    o::Write<o::LO> numNotInElem(1,0,"search_numNotInElem");
    auto checkParent=PS_LAMBDA(int e,int pid,bool mask){
      if(mask && !ptcl_done(pid)){
        const auto result=check(elem_ids(pid),e,pid,x_ps_orig,x_ps_tgt,pids,tol,debug,rank);
        if(result.certified)return;
        elem_ids(pid)=result.element;
        if(result.element<0){ptcl_done(pid)=1;Kokkos::atomic_add(&numNotInElem[0],1);}
      }
      if(initialized_next.size())initialized_next(pid)=elem_ids(pid);
    };
    detail::search_parallel_for(ptcls,checkParent,"search_checkParent");
    o::HostRead<o::LO> count(numNotInElem);
    if(count[0]>0)printError("[WARNING] Rank %d: %d particles are not located in their starting elements and could not be recovered. Deleting them...\n",rank,count[0]);
    return count[0];
  }

  template <class ParticleType, typename Origin, typename SegmentInt, typename Target>
  o::LO check_initial_parents(o::Mesh mesh, ParticleStructure<ParticleType>* ptcls,
                              Origin x_ps_orig, Target x_ps_tgt, SegmentInt pids,
                              SearchInteger<ParticleType> elem_ids, SearchInteger<ParticleType> ptcl_done,
                              o::Reals elmArea, const o::Real& tol, bool debug = false,
                              o::Reals search_maps = {}) {
    if (mesh.dim() == 2) return check_initial_parents_dim<2>(mesh, ptcls, x_ps_orig, x_ps_tgt, pids, elem_ids, ptcl_done, elmArea, tol, debug, search_maps);
    OMEGA_H_CHECK(mesh.dim() == 3);
    return check_initial_parents_dim<3>(mesh, ptcls, x_ps_orig, x_ps_tgt, pids, elem_ids, ptcl_done, elmArea, tol, debug, search_maps);
  }

  // Uses Moller Trumbore line triangle intersection method
  /*
    Möller and Trumbore, « Fast, Minimum Storage Ray-Triangle Intersection », Journal of Graphics Tools, vol. 2,‎ 1997, p. 21–28
    https://cadxfem.org/inf/Fast%20MinimumStorage%20RayTriangle%20Intersection.pdf
   */
  OMEGA_H_DEVICE bool ray_intersects_triangle(const o::Few<o::Vector<3>, 3>& faceVerts,
                                                    const o::Vector<3>& orig, const o::Vector<3>& dest,
                                                    o::Vector<3>& xpoint, const o::Real tol, const o::LO flip,
                                                    o::Real& dproj, o::Real& closeness, o::Real& intersection_parametric_coord) {
    const o::LO vtx1 = 2 - flip;
    const o::LO vtx2 = flip + 1;
    const o::Vector<3> edge1 = faceVerts[vtx1] - faceVerts[0];
    const o::Vector<3> edge2 = faceVerts[vtx2] - faceVerts[0];
    const o::Vector<3> displacement = dest-orig;
    const o::Real seg_length = o::norm(displacement);
    if (seg_length == 0) {
      xpoint = orig;
      intersection_parametric_coord = 0;
      dproj = closeness = 0;
      return false;
    }
    const o::Vector<3> dir = displacement/seg_length;
    const o::Vector<3> faceNorm = o::cross(edge2, edge1);
    const o::Vector<3> pvec = o::cross(dir, edge2);
    dproj = o::inner_product(dir, faceNorm);
    const o::Real invdet = 1.0/dproj;
    //u, v, (1-u-v) define the intersection point on the plane of the triangle
    const o::Vector<3> tvec = orig - faceVerts[0];
    const o::Real u = invdet * o::inner_product(tvec, pvec);
    const o::Vector<3> qvec = o::cross(tvec, edge1);
    const o::Real v = invdet * o::inner_product(dir, qvec);
    //t is the distance the intersection point is along the particle path
    const o::Real t = invdet * o::inner_product(edge2, qvec);
    intersection_parametric_coord = t/seg_length;
    xpoint = orig + dir * t;
    closeness = Kokkos::max(Kokkos::max(Kokkos::min(Kokkos::fabs(u), Kokkos::fabs(1 - u)), Kokkos::min(Kokkos::fabs(v), Kokkos::fabs(1 - v))), Kokkos::min(Kokkos::fabs(u + v), Kokkos::fabs(1 - u - v)));
    return (dproj >= tol) && (t >= -tol) && (u >= -tol) && (v >= -tol) && (u+v <= 1.0 + 2 * tol);
  }

  [[deprecated("[Deprecated] Consider using ray_intersects_triangle or "
               "line_segment_intersects_triangle instead.")]]
  OMEGA_H_DEVICE bool moller_trumbore_line_triangle(
      const o::Few<o::Vector<3>, 3> &faceVerts, const o::Vector<3> &orig,
      const o::Vector<3> &dest, o::Vector<3> &xpoint, const o::Real tol,
      const o::LO flip, o::Real &dproj, o::Real &closeness) {
    o::Real intersection_parametric_coord;
    return ray_intersects_triangle(faceVerts, orig, dest, xpoint, tol, flip,
                                   dproj, closeness,
                                   intersection_parametric_coord);
  }

  OMEGA_H_DEVICE bool line_segment_intersects_triangle(
      const o::Few<o::Vector<3>, 3> &faceVerts, const o::Vector<3> &orig,
      const o::Vector<3> &dest, o::Vector<3> &xpoint, const o::Real tol,
      const o::LO flip, o::Real &dproj, o::Real &closeness,
      o::Real &intersection_parametric_coord) {
    bool ray_intersects =
        ray_intersects_triangle(faceVerts, orig, dest, xpoint, tol, flip, dproj,
                                closeness, intersection_parametric_coord);
    return ray_intersects && intersection_parametric_coord <= 1 + tol;
  }

  //Simple 2d line segment intersection routine
  OMEGA_H_DEVICE bool line_edge_2d(const o::Few<o::Vector<2>, 2>& edgeVerts,
                                   const o::Vector<2>& orig, const o::Vector<2>& dest,
                                   o::Vector<2>& xpoint, o::Real tol, o::LO flip) {
    const o::LO vtx1 = flip;
    const o::LO vtx2 = !flip;
    const o::Vector<2> path = dest - orig;
    const o::Vector<2> edge = edgeVerts[vtx2] - edgeVerts[vtx1];
    const o::Vector<2> norm = o::perp(edge);
    const o::Vector<2> normp = o::perp(path);
    const o::Real det = -o::inner_product(norm, path);
    const o::Real s = o::inner_product(normp, orig - edgeVerts[vtx1]);
    const o::Real t = o::inner_product(norm, orig - edgeVerts[vtx1]);
    xpoint = orig + (t / det) * path;
    return det >= tol && s >= -tol && s <= det+tol && t >= -tol && t <= det+tol;
  }

  // Select an edge actually crossed by the segment, rather than a direction
  // inferred from the destination. Shared by the batch and device point APIs.
  OMEGA_H_DEVICE o::LO find_segment_exit_edge(
      const o::Matrix<2, 3>& triangle, const o::Vector<2>& origin,
      const o::Vector<2>& target, o::LO previous_side, o::Real tol,
      o::Vector<2>& point) {
    const auto ab = triangle[1] - triangle[0];
    const auto ac = triangle[2] - triangle[0];
    const bool flip = ab[0] * ac[1] - ab[1] * ac[0] < 0;
    o::LO selected = -1;
    point = target;
    if (o::inner_product(target - origin, target - origin) == 0) return -1;
    for (int side = 0; side < 3; ++side) {
      if (side == previous_side) continue;
      const auto a = o::simplex_down_template(2, 1, side, 0);
      const auto b = o::simplex_down_template(2, 1, side, 1);
      o::Few<o::Vector<2>, 2> edge;
      edge[0] = triangle[a];
      edge[1] = triangle[b];
      o::Vector<2> candidate;
      if (!line_edge_2d(edge, origin, target, candidate, tol, flip)) continue;
      selected = side;
      point = candidate;
    }
    return selected;
  }

  enum class SearchPointOutput { all, boundary, none };
  enum class SearchAdvanceMode { callback, legacy, remove_on_exit };

  struct SearchGeometryOptions {
    bool check_destination = false;
    LegacySearchKind kind = LegacySearchKind::two_dimensional;
    SearchPointOutput points = SearchPointOutput::all;
    SearchAdvanceMode advance = SearchAdvanceMode::callback;
    o::Write<o::LO> failures;
    bool record_faces = false;
  };

  struct NoSearchAdvance {
    OMEGA_H_DEVICE void operator()(int) const {}
  };

  template<int Dim>
  OMEGA_H_DEVICE void advance_search_particle(const o::Adj& upward,
      o::LO& elements,o::LO& next,o::LO& faces,o::LO& exits,o::LO& done,
      const SearchGeometryOptions& options,bool find_neighbor){
      if (done) return;
      const auto current = elements;
      const auto exit = exits;
      const bool legacy = options.advance == SearchAdvanceMode::legacy;
      if (legacy && exit == -1) {
        Kokkos::atomic_add(&options.failures[0],1);
        next = current;
        done = 1;
        return;
      }
      if (find_neighbor && exit != -1) {
        const auto first = upward.a2ab[exit];
        const auto count = upward.a2ab[exit+1]-first;
        if (count == 1) next = -1;
        else if (count == 2) {
          const auto a = upward.ab2b[first];
          const auto b = upward.ab2b[first+1];
          OMEGA_H_CHECK(a != b && (a == current || b == current));
          next = a == current ? b : a;
        } else OMEGA_H_CHECK(false);
      }
      const auto destination = !legacy && exit == -1 ? current : next;
      const bool outside = destination == -1;
      if (legacy) {
        if constexpr (Dim == 3) if (outside) faces = exit;
      } else if (options.record_faces) faces = outside ? exit : -1;
      elements = destination;
      done = outside || (!legacy && exit == -1);
  }

  template <int Dim, class Integer>
  struct NativeSearchAdvance {
    o::Adj upward;
    Integer elements, next, faces, exits, done;
    SearchGeometryOptions options;
    bool find_neighbor;

    OMEGA_H_DEVICE void operator()(int pid) const {
      if(faces.size()){
        advance_search_particle<Dim>(upward,elements(pid),next(pid),faces(pid),exits(pid),done(pid),options,find_neighbor);
      }else{
        o::LO unused_face=-1;
        advance_search_particle<Dim>(upward,elements(pid),next(pid),unused_face,exits(pid),done(pid),options,find_neighbor);
      }
    }
  };

  template <int Dim, class ParticleType>
  void apply_search_advance(o::Mesh& mesh, ParticleStructure<ParticleType>* particles,
      SearchInteger<ParticleType> elements, SearchInteger<ParticleType> next, SearchInteger<ParticleType> faces,
      SearchInteger<ParticleType> exits, SearchInteger<ParticleType> done, SearchGeometryOptions options) {
    detail::require_particle_field(particles,elements);
    detail::require_particle_field(particles,next);
    detail::require_particle_field(particles,faces,true);
    detail::require_particle_field(particles,exits);
    detail::require_particle_field(particles,done);
    const NativeSearchAdvance<Dim,SearchInteger<ParticleType>> advance{mesh.ask_up(Dim-1,Dim),
        elements,next,faces,exits,done,options,false};
    auto handle = PS_LAMBDA(int, int pid, bool mask) { if (mask) advance(pid); };
    parallel_for(particles,handle,"search_advance");
  }

  template <class ParticleType, typename Origin>
  struct LegacySurfaceIntersection;

  template <typename Func>
  SearchGeometryOptions search_geometry_options(const Func&) { return {}; }

  template <class ParticleType, typename Origin>
  SearchGeometryOptions search_geometry_options(
      const LegacySurfaceIntersection<ParticleType, Origin>& policy);

  template <int Dim, typename Target>
  OMEGA_H_DEVICE bool legacy_destination_contained(const o::LOs& vertices,
      const o::Reals& coordinates, LegacySearchKind kind,
      o::LO element, int pid, const Target& target) {
    if constexpr (Dim == 2) {
      const auto triangle = o::gather_vectors<3,2>(coordinates,
          o::gather_verts<3>(vertices,element));
      return all_positive(o::barycentric_from_global<2,2>(makeVector2(pid,target),triangle));
    } else {
      if (kind == LegacySearchKind::three_dimensional)
        return isPointWithinElemTet(vertices,coordinates,makeVector3(pid,target),element,1e-20);
      const auto tetrahedron = o::gather_vectors<4,3>(coordinates,
          o::gather_verts<4>(vertices,element));
      o::Vector<4> bcc;
      find_barycentric_tet(tetrahedron,makeVector3(pid,target),bcc);
      return all_positive(bcc,1e-10);
    }
  }

  template<int Dim>
  struct SearchExitEvent {
    o::LO exit;
    bool done=false,update_exit=true,write_point=false,advance=false;
    o::Vector<Dim> point=o::zero_vector<Dim>();
  };

  // Geometry returns a per-particle event. Storage callers use their native
  // indexing: slices(pid,component), or the existing public array outputs.
  template<int Dim>
  struct SearchExitGeometry {
    o::LOs elm2verts,elmDown,bridgeVerts,boundary_offsets;
    o::Reals coords,search_maps;
    o::Real tol;
    SearchGeometryOptions options;
    SearchExitGeometry(o::Mesh& mesh,o::Real tolerance,SearchGeometryOptions policy,o::Reals maps)
        :coords(mesh.coords()),search_maps(maps),tol(tolerance),options(policy){
      elm2verts=mesh.ask_elem_verts();elmDown=mesh.ask_down(Dim,Dim-1).ab2b;
      bridgeVerts=mesh.ask_verts_of(Dim-1);
      if(options.points==SearchPointOutput::boundary)boundary_offsets=mesh.ask_up(Dim-1,Dim).a2ab;
    }
    template<typename Origin,typename Target>
    OMEGA_H_DEVICE SearchExitEvent<Dim> operator()(int searchElm,int previous,int ptcl,
        const Origin& x_ps_orig,const Target& x_ps_tgt) const {
      OMEGA_H_CHECK(searchElm>=0);
      SearchExitEvent<Dim> event;event.exit=previous;
      if constexpr(Dim==2){
        const auto dest = makeVector2(ptcl, x_ps_tgt);
        const auto destination_location = search_map_location<2>(search_maps,searchElm,dest);
        if (destination_location == 1) {
          if (options.check_destination) {event.done=true;event.update_exit=false;}
          else event.exit = -1;
          event.advance=true;
          return event;
        }
        if (options.check_destination && destination_location == 0 && legacy_destination_contained<2>(
            elm2verts,coords,options.kind,searchElm,ptcl,x_ps_tgt)) {
          {event.done=true;event.update_exit=false;}
          return event;
        }
        const auto faceVerts = o::gather_verts<3>(elm2verts, searchElm);
        const auto faceCoords = o::gather_vectors<3,2>(coords, faceVerts);
        const auto orig = makeVector2(ptcl, x_ps_orig);
        const auto edge_ids = o::gather_down<3>(elmDown, searchElm);
        o::LO previous_side = -1;
        for (int side = 0; side < 3; ++side)
          if (edge_ids[side] == event.exit) previous_side = side;
        o::Vector<2> point;
        const auto side = find_segment_exit_edge(faceCoords, orig, dest,
                                                  previous_side, tol, point);
        event.exit = side == -1 ? -1 : edge_ids[side];
        // Fuad's 2D API retains the last crossing when no further side is hit.
        if (side != -1 && options.points == SearchPointOutput::all) {
          event.point=point;event.write_point=true;
        }
        event.advance=true;
        return event;
      }else{
        const auto dest = makeVector3(ptcl, x_ps_tgt);
        const auto destination_location = search_map_location<3>(search_maps,searchElm,dest);
        if (destination_location == 1) {
          if (options.check_destination) {event.done=true;event.update_exit=false;}
          else {
            event.exit = -1;
            if (options.points == SearchPointOutput::all)
              {event.point=dest;event.write_point=true;}
          }
          event.advance=true;
          return event;
        }
        if (options.check_destination && destination_location == 0 && legacy_destination_contained<3>(
            elm2verts,coords,options.kind,searchElm,ptcl,x_ps_tgt)) {
          {event.done=true;event.update_exit=false;}
          return event;
        }
        const auto tetv2v = o::gather_verts<4>(elm2verts, searchElm);
          const auto tetCoords = o::gather_vectors<4,3>(coords, tetv2v);
        const auto orig = makeVector3(ptcl, x_ps_orig);
        const auto face_ids = o::gather_down<4>(elmDown, searchElm);
        auto xpts = o::zero_vector<3>();
        auto bestPoint = o::zero_vector<3>();
        const o::LO prevExit = event.exit;
        o::LO selectedFace = -1;
        o::Real bestInteriority = -1e30;
        for(int fi=0; fi<4; ++fi) {
          const auto face_id = face_ids[fi];
          if (face_id == prevExit)
            continue;
          const auto fv2v = o::gather_verts<3>(bridgeVerts, face_id);
          const auto face = o::gather_vectors<3,3>(coords, fv2v);
          const o::LO flip = isFaceFlipped(fi, fv2v, tetv2v);
          o::Real dproj;
          o::Real closeness;
          o::Real intersection_parametric_coord;
          const bool success = line_segment_intersects_triangle(face, orig, dest, xpts, tol, flip, dproj,
                                                       closeness, intersection_parametric_coord);
          if (success) {
            //A ray passing within tolerance of an element edge (or vertex)
            //makes several faces report an intersection. The true exit
            //face is the one whose triangle contains the crossing point in
            //its interior, so pick the face with the most interior
            //crossing instead of the last successful face.
            Omega_h::Vector<3> faceBcc;
            o::Real interiority = -1.0;
            if (find_barycentric_tri_simple(face, xpts, faceBcc)) {
              interiority = Kokkos::min(Kokkos::min(faceBcc[0], faceBcc[1]),
                                        faceBcc[2]);
            }
            if (interiority > bestInteriority) {
              bestInteriority = interiority;
              selectedFace = face_id;
              bestPoint = xpts;
            }
          }
        }

        event.exit = selectedFace;
        if (options.points == SearchPointOutput::all) {
          const auto point = selectedFace == -1 ? dest : bestPoint;
          event.point=point;event.write_point=true;
        } else if (options.points == SearchPointOutput::boundary && selectedFace != -1 &&
            boundary_offsets[selectedFace+1] - boundary_offsets[selectedFace] == 1) {
          event.point=bestPoint;event.write_point=true;
        }
        event.advance=true;
        return event;
      }
    }
  };

  template <int Dim, class Backend, typename Origin, typename Target, typename Integer, typename Point,
      typename Advance = NoSearchAdvance>
  void find_exit_face_dim(o::Mesh mesh, Backend* ptcls,
                      Origin x_ps_orig, Target x_ps_tgt,
                      Integer elem_ids,Integer ptcl_done,
                      Integer lastExit,Point xPoints,const o::Real& tol,
                      SearchGeometryOptions options = {},o::Reals search_maps = {},
                      Advance advance = {}) {
    detail::require_particle_field(ptcls,x_ps_orig);
    detail::require_particle_field(ptcls,x_ps_tgt);
    detail::require_particle_field(ptcls,elem_ids);
    detail::require_particle_field(ptcls,ptcl_done);
    detail::require_particle_field(ptcls,lastExit);
    detail::require_particle_field(ptcls,xPoints,true);
    const SearchExitGeometry<Dim> geometry(mesh,tol,options,search_maps);
    auto findExitFace=PS_LAMBDA(int,int pid,bool mask){
      if(!mask || ptcl_done(pid))return;
      const auto event=geometry(elem_ids(pid),lastExit(pid),pid,x_ps_orig,x_ps_tgt);
      if(event.done)ptcl_done(pid)=1;
      if(event.update_exit)lastExit(pid)=event.exit;
      if(event.write_point)for(int d=0;d<Dim;++d)xPoints(pid,d)=event.point[d];
      if(event.advance)advance(pid);
    };
    detail::search_parallel_for(ptcls,findExitFace,Dim==2?"search_findExitFace_intersect_2d":"search_findExitFace_intersect_3d");
  }

  template <class ParticleType, typename Origin, typename Target>
  void find_exit_face(o::Mesh mesh, ParticleStructure<ParticleType>* ptcls,
                      Origin x_ps_orig, Target x_ps_tgt,
                      SearchInteger<ParticleType> elem_ids, SearchInteger<ParticleType> ptcl_done,
                      SearchInteger<ParticleType> lastExit,
                      SearchPoint<ParticleType> xPoints, const o::Real& tol,
                      SearchGeometryOptions options = {}, o::Reals search_maps = {}) {
    if (mesh.dim() == 2) find_exit_face_dim<2>(mesh, ptcls, x_ps_orig, x_ps_tgt, elem_ids, ptcl_done, lastExit, xPoints, tol, options, search_maps);
    else {
      OMEGA_H_CHECK(mesh.dim() == 3);
      find_exit_face_dim<3>(mesh, ptcls, x_ps_orig, x_ps_tgt, elem_ids, ptcl_done, lastExit, xPoints, tol, options, search_maps);
    }
  }

  template <class Backend, typename Integer>
  void find_next_element(o::Mesh& mesh, Backend* ptcls,
                         Integer elem_ids, Integer next_element, Integer ptcl_done,
                         Integer lastExit) {
    detail::require_particle_field(ptcls,elem_ids);
    detail::require_particle_field(ptcls,next_element);
    detail::require_particle_field(ptcls,ptcl_done);
    detail::require_particle_field(ptcls,lastExit);
    int dim = mesh.dim();
    const auto faces2elms = mesh.ask_up(dim-1, dim);
    auto e2f_vals = faces2elms.ab2b; // CSR value array
    auto e2f_offsets = faces2elms.a2ab; // CSR offset array, index by mesh edge ids
    auto setNextElm = PS_LAMBDA(const int& e, const int& pid, const int& mask) {
      if( mask > 0 && !ptcl_done(pid) ) {
        auto bridge = lastExit(pid);
        if (bridge != -1) {
            auto searchElm = elem_ids(pid);
            auto e2f_first = e2f_offsets[bridge];
            auto e2f_last = e2f_offsets[bridge+1];
            auto upFaces = e2f_last - e2f_first;
            if (upFaces == 1) { // particle at Geometry boundary
                next_element(pid) = -1;
            }
            else if (upFaces==2) { // particle at element boundary to enter next element
                assert(upFaces == 2);
                auto faceA = e2f_vals[e2f_first];
                auto faceB = e2f_vals[e2f_first + 1];
                assert(faceA != faceB);
                assert(faceA == searchElm || faceB == searchElm);
                auto nextElm = (faceA == searchElm) ? faceB : faceA;
                next_element(pid) = nextElm;
            } else {
                OMEGA_H_CHECK_PRINTF(false, "Found invalid number of adjacent elements %d\n", upFaces);
            }
        }
      }
    };
    detail::search_parallel_for(ptcls, setNextElm, "pumipic_setNextElm");
  }

  template <typename Array>
  o::Real compute_tolerance_from_area(Array elmArea) {
    o::Real min_area;
    Kokkos::parallel_reduce(elmArea.size(), OMEGA_H_LAMBDA(const o::LO elm, o::Real& area) {
        if (Kokkos::fabs(elmArea[elm]) < area)
          area = Kokkos::fabs(elmArea[elm]);
      }, Kokkos::Min<o::Real>(min_area));
    o::Real tol = Kokkos::max(1e-15 / min_area, 1e-8);
    printInfo("Min area is: %.15f, Planned tol is %.15f\n", min_area, tol);
    return tol;
  }

  /**
  * @brief Particle tracing through mesh
  *
  * Starting at the initial position, the particles are traced through the mesh (both 2D and 3D)
  * until they are all marked "done" by the particle handler "func" at element boundary or destination. 
  * It gives back the parent element ids for the new positions of the particles,
  * the exit face ids for the particles that leave the domain, and the last intersection point for 
  * the particles.
  *
  * Every search follows a line segment. requireIntersection only controls returned intersection arrays.
  *
  *
  * @tparam ParticleType Particle type
  * @tparam Segment3d Segment type for particle position
  * @tparam SegmentInt Segment type for particle ids
  * @tparam Func Callable type object
  * @param mesh Omega_h mesh to search on
  * @param ptcls Particle structure
  * @param x_ps_orig Particle starting position
  * @param x_ps_tgt Particle target position
  * @param pids Particle ids
  * @param elem_ids Paricle parent element ids
  * @param next_element Next element over the exit face
  * @param requireIntersection True if intersection is required
  * @param inter_faces Exit faces for particles at domain boundary
  * @param inter_points Stores intersection points for particles at each face
  * @param looplimit Maximum number of iterations
  * @param debug True if debug information is printed
  * @param func Callable object to handle particles at element sides or destination
  * @param elmArea Element areas/volumes based on the mesh dimension
  * @param pctl_done if particle done (internal state) if not sure, pass empty array of size 0
  * @param given_tol Relative neighbor-altitude scale for physical entity tolerances (default 1e-8)
  * @return True if all particles are found at destination or left domain
  */
  // A named host callback context also keeps CUDA extended-lambda enclosing
  // template arguments independent of function-local lambda types.
  template<class ParticleType,class Func,class Origin,class Target>
  struct SearchBatchCallback {
    o::Mesh& mesh;
    ParticleStructure<ParticleType>* particles;
    Func& function;
    SearchInteger<ParticleType>& elements;
    SearchInteger<ParticleType>& next;
    SearchInteger<ParticleType>& faces;
    SearchInteger<ParticleType>& exits;
    SearchPoint<ParticleType>& crossing;
    SearchInteger<ParticleType>& done;
    Origin origin;
    Target target;
    void operator()(){
      function(mesh,particles,elements,next,faces,exits,crossing,done,origin,target);
      detail::require_particle_field(particles,elements);
      detail::require_particle_field(particles,next);
      detail::require_particle_field(particles,faces,true);
      detail::require_particle_field(particles,exits);
      detail::require_particle_field(particles,crossing,true);
      detail::require_particle_field(particles,done);
    }
  };

  // A legacy face is an output for callbacks; topology at an edge or vertex
  // comes from the full entity star, never from crossing this face alone.
  template<int Dim>
  OMEGA_H_DEVICE int entity_boundary_face(
      const detail::entity::EntityTraceGeometry<Dim>& geometry,
      detail::entity::Location contact,const o::Vector<Dim>& direction,int fallback) {
    if(contact.dim<0||contact.dim>=Dim)return fallback;
    const auto& up=geometry.incident[contact.dim];
    int selected=-1;
    for(int a=up.a2ab[contact.id];a<up.a2ab[contact.id+1];++a){
      const int cell=up.ab2b[a];
      for(int v=0;v<=Dim;++v){
        const int face=geometry.opposite_facets[(Dim+1)*cell+v];
        if(geometry.facet_degrees[face+1]-geometry.facet_degrees[face]!=1||
            !geometry.facet_contains(face,contact))continue;
        const auto slope=geometry.plane_value(face,direction,true);
        if(geometry.inward_signs[(Dim+1)*cell+v]*slope.value >= -slope.error)continue;
        if(selected<0||geometry.entities.global_ids[Dim-1][face]<
            geometry.entities.global_ids[Dim-1][selected])selected=face;
      }
    }
    return selected>=0?selected:fallback;
  }

  template<int Dim,class Backend,class Origin,class Target,class Integer,class Point,class Storage>
  void find_entity_event_dim(Backend* particles,Origin origin,Target target,
      Integer elements,Integer next,Integer done,Integer exits,Point points,
      const Storage& storage,const detail::entity::EntityTraceGeometry<Dim>& entity_geometry,
      SearchGeometryOptions options,NativeSearchAdvance<Dim,Integer> advance,
      o::Write<int> failures) {
    const auto geometry=entity_geometry;
    auto event_kernel=PS_LAMBDA(int,int pid,bool mask){
      if(!mask||done(pid))return;
      namespace entity=detail::entity;
      o::Vector<Dim> initial,destination,current,anchor;
      bool reset=false,redirected=false;
      for(int d=0;d<Dim;++d){
        initial[d]=origin(pid,d);destination[d]=target(pid,d);
        current[d]=storage.position(pid,d);anchor[d]=storage.anchor(pid,d);
        reset|=initial[d]!=storage.segment_origin(pid,d);
        if(options.advance==SearchAdvanceMode::callback)
          redirected|=destination[d]!=storage.segment_target(pid,d);
      }
      entity::Location location{storage.entity_id(pid),storage.entity_dim(pid)};
      entity::Location contact{storage.contact_id(pid),storage.contact_dim(pid)};
      int incoming=redirected?-1:storage.incoming(pid);
      // A callback can begin a new segment. Its true origin is authoritative.
      if(reset){
        current=initial;int carrier=elements(pid);
        location=geometry.initial_location(carrier,current);elements(pid)=carrier;
        contact={};incoming=-1;
        for(int d=0;d<Dim;++d)storage.segment_origin(pid,d)=initial[d];
      }
      if(reset||redirected){
        anchor=current;
        for(int d=0;d<Dim;++d)storage.anchor(pid,d)=anchor[d];
      }
      bool stationary=true;
      for(int d=0;d<Dim;++d)stationary&=current[d]==destination[d];
      entity::EntityEvent<Dim> event;
      if(stationary){
        event.location=location;
        event.source_region=entity::outgoing_region(geometry,location,current,destination);
        if(event.source_region<0){done(pid)=1;Kokkos::atomic_inc(&failures[0]);return;}
        event.point=destination;event.fraction=1;event.kind=entity::EventKind::destination;
      }else event=entity::first_entity_event(geometry,location,current,destination,contact,incoming,&anchor);
      if(event.kind==entity::EventKind::uncertain){
        // Keep the valid checkpoint and report failure rather than silently
        // completing a partial trajectory or looping indefinitely.
        done(pid)=1;Kokkos::atomic_inc(&failures[0]);return;
      }
      int face=event.exit_facet;
      int following=event.source_region;
      if(event.kind==entity::EventKind::boundary){
        following=entity::outgoing_region(geometry,event.location,event.point,destination,
            event.crossing,event.source_region);
        if(following==-2){done(pid)=1;Kokkos::atomic_inc(&failures[0]);return;}
        if(following==-1)face=entity_boundary_face(geometry,event.crossing,destination-event.point,face);
      }else if(event.kind==entity::EventKind::exited){
        following=-1;face=entity_boundary_face(geometry,contact.dim>=0?contact:event.location,
            destination-current,exits(pid));
      }
      if(event.source_region>=0)elements(pid)=event.source_region;
      next(pid)=following;
      storage.entity_id(pid)=event.location.id;storage.entity_dim(pid)=event.location.dim;
      storage.contact_id(pid)=event.crossing.id;storage.contact_dim(pid)=event.crossing.dim;
      storage.incoming(pid)=event.source_region;
      for(int d=0;d<Dim;++d){
        storage.position(pid,d)=event.point[d];
        if(options.advance==SearchAdvanceMode::callback)storage.segment_target(pid,d)=destination[d];
      }
      if(event.kind==entity::EventKind::destination&&options.check_destination){done(pid)=1;return;}
      exits(pid)=face;
      const bool write_point=options.points==SearchPointOutput::all?
          (Dim==3||event.kind!=entity::EventKind::destination):
          (options.points==SearchPointOutput::boundary&&following==-1);
      if(write_point)for(int d=0;d<Dim;++d)points(pid,d)=event.point[d];
      if(options.advance!=SearchAdvanceMode::callback)advance(pid);
    };
    detail::search_parallel_for(particles,event_kernel,"search_entity_event");
  }

  template <int Dim, class Backend, typename Origin, typename SegmentInt, typename Func, typename Target, typename Integer, typename Point, typename Storage, typename Invoke>
  bool trace_particle_through_mesh_native_dim(o::Mesh& mesh, Backend* ptcls,
                   Origin x_ps_orig, Target x_ps_tgt, SegmentInt pids,
                   Integer& elem_ids,
                   Integer& next_element,
                   bool requireIntersection,
                   Integer& inter_faces,
                   Point& inter_points,
                   Integer& lastExit,
                   int looplimit,
                   bool debug,
                   Func& func,
                   o::Reals& elmArea,
                   Integer& ptcl_done,
                   std::optional<o::Real> given_tol,
                   o::Reals search_maps, const Storage& storage,
                   bool initialize_parents, bool initialize_done, Invoke& invoke) {
    //Initialize timer
    const auto btime = pumipic_prebarrier(mesh.comm()->get_impl());
    Kokkos::Profiling::pushRegion("pumipic_search_mesh");
    Kokkos::Timer timer;

    //Initial setup
    const auto psCapacity = ptcls->capacity();
    if (!search_maps.size()) search_maps = compute_search_maps_dim<Dim>(mesh);

    if (!lastExit.isAllocated()) lastExit=storage.last_exit;

    o::Real tol = 0;
    if (!given_tol.has_value() || given_tol.value() <= 0) {
        tol = 1e-8;
    } else {
        tol = given_tol.value();
    }
    
    int rank;
    MPI_Comm_rank(mesh.comm()->get_impl(), &rank);
    
    constexpr int dim = Dim;
    OMEGA_H_CHECK(mesh.dim() == 2 || mesh.dim() == 3);
    if (initialize_parents)
      elem_ids = storage.element;
    if (initialize_done) ptcl_done=storage.done;
    if (!next_element.isAllocated()) next_element=storage.next;
    auto initialize = PS_LAMBDA(const int parent, const int pid, const bool mask) {
      if (initialize_parents && mask) elem_ids(pid) = parent;
      if (!mask) elem_ids(pid) = -1;
      if (initialize_done) ptcl_done(pid) = 0;
      if (!mask || elem_ids(pid) == -1) ptcl_done(pid) = 1;
      next_element(pid) = elem_ids(pid);
      // A new segment may go back through the previous trace's last exit.
      lastExit(pid) = -1;
    };
    detail::search_parallel_for(ptcls, initialize, "search_initialize");

    if (requireIntersection) {
      if (!inter_points.isAllocated()) inter_points=storage.point;
      if (!inter_faces.isAllocated()) inter_faces=storage.face;
      auto initializeIntersection = PS_LAMBDA(int,int pid,bool mask) {
        if (!mask) return;
        for(int d=0;d<dim;++d) inter_points(pid,d)=0;
        inter_faces(pid)=-1;
      };
      detail::search_parallel_for(ptcls,initializeIntersection,"search_initializeIntersection");
    }
    const auto geometry=search_geometry_options(func);
    // Custom callbacks still receive crossing coordinates with public output
    // disabled. That workspace is also a particle member.
    auto crossing_points = geometry.points == SearchPointOutput::none ? Point{} :
        (requireIntersection || geometry.points == SearchPointOutput::boundary ? inter_points : storage.crossing);

    if(!requireIntersection && geometry.points==SearchPointOutput::all) {
      auto reset_crossing=PS_LAMBDA(int,int pid,bool mask){
        if(mask)for(int d=0;d<dim;++d)crossing_points(pid,d)=0;
      };
      detail::search_parallel_for(ptcls,reset_crossing,"search_initialize_crossing_member");
    }

    // Initial ownership is supplied by the particle structure or caller.
    // Entity localization below validates the actual position; the legacy
    // area-based recovery can move valid thin/reflected starts to a wrong cell.

    bool found = false;
    int loops = 0;
    const NativeSearchAdvance<Dim,Integer> native_advance{mesh.ask_up(Dim-1,Dim),
        elem_ids,next_element,inter_faces,lastExit,ptcl_done,geometry,false};

    // Geometry and physical tolerance bands are mesh-owned. Continuation
    // state is particle-owned and uses the same native segment indexing.
    std::array<double,Dim+1> factors;
    for(int d=0;d<=Dim;++d)factors[d]=tol;
    const auto entity_tolerances=detail::entity::neighbor_tolerances<Dim>(mesh,factors);
    const detail::entity::EntityTraceGeometry<Dim> entity_geometry(mesh,entity_tolerances);
    o::Write<int> event_failures(1,0);
    auto initialize_entity=PS_LAMBDA(int,int pid,bool mask){
      if(!mask||ptcl_done(pid))return;
      o::Vector<Dim> point;
      for(int d=0;d<Dim;++d){
        point[d]=x_ps_orig(pid,d);
        storage.position(pid,d)=storage.segment_origin(pid,d)=storage.anchor(pid,d)=point[d];
        if(geometry.advance==SearchAdvanceMode::callback)storage.segment_target(pid,d)=x_ps_tgt(pid,d);
      }
      int carrier=elem_ids(pid);
      const auto location=entity_geometry.initial_location(carrier,point);
      elem_ids(pid)=next_element(pid)=carrier;
      storage.entity_id(pid)=location.id;storage.entity_dim(pid)=location.dim;
      storage.contact_id(pid)=storage.contact_dim(pid)=storage.incoming(pid)=-1;
    };
    detail::search_parallel_for(ptcls,initialize_entity,"search_initialize_entity");

    while (!found) {
      find_entity_event_dim<Dim>(ptcls,x_ps_orig,x_ps_tgt,elem_ids,next_element,
          ptcl_done,lastExit,crossing_points,storage,entity_geometry,geometry,
          native_advance,event_failures);
      if(geometry.advance==SearchAdvanceMode::callback)invoke();

      //Check if all particles are found
      auto completion=ptcl_done;
      found=detail::search_count_if(ptcls,OMEGA_H_LAMBDA(int pid){return !completion(pid);},
          "search_unfinished_particles")==0;
      ++loops;

      //Check iteration count
      if(!found && looplimit && loops >= looplimit) {
        Omega_h::Write<o::LO> numNotFound(1,0);
        auto ptclsNotFound = PS_LAMBDA(const int& e, const int& pid, const int& mask) {
          if( mask > 0 && !ptcl_done(pid) ) {
            auto searchElm = elem_ids(pid);
            auto ptcl = pids(pid);
            const auto ptclDest = makeVector2(pid, x_ps_orig);
            const auto ptclOrigin = makeVector2(pid, x_ps_tgt);
            if (debug) {
              printInfo("rank %d elm %d ptcl %d notFound %.15f %.15f to %.15f %.15f\n",
                     rank, searchElm, ptcl, ptclOrigin[0], ptclOrigin[1],
                     ptclDest[0], ptclDest[1]);
            }
            Kokkos::atomic_add(&(numNotFound[0]), 1);
          }
        };
        detail::search_parallel_for(ptcls, ptclsNotFound, "ptclsNotFound");
        Omega_h::HostWrite<o::LO> numNotFound_h(numNotFound);
        printError( "ERROR:Rank %d: loop limit %d exceeded. %d particles were "
                "not found.\n", rank, looplimit, numNotFound_h[0]);
        break;
      }

    }
    RecordTime("pumipic search_mesh", timer.seconds(), btime);
    char buffer[1024];
    sprintf(buffer, "%d pumipic search_mesh loops %d", rank, loops);
    PrintAdditionalTimeInfo(buffer, 1);
    Kokkos::Profiling::popRegion();
    return found && o::HostRead<int>(event_failures)[0]==0;
  }

  template <int Dim, class ParticleType, typename Origin, typename SegmentInt, typename Func, typename Target>
  bool trace_particle_through_mesh_dim(o::Mesh& mesh, ParticleStructure<ParticleType>* ptcls,
                   Origin x_ps_orig, Target x_ps_tgt, SegmentInt pids,
                   SearchInteger<ParticleType>& elem_ids,
                   SearchInteger<ParticleType>& next_element,
                   bool requireIntersection,
                   SearchInteger<ParticleType>& inter_faces,
                   SearchPoint<ParticleType>& inter_points,
                   SearchInteger<ParticleType>& lastExit,
                   int looplimit,
                   bool debug,
                   Func& func,
                   o::Reals& elmArea,
                   SearchInteger<ParticleType>& ptcl_done,
                   std::optional<o::Real> given_tol = std::nullopt,
                   o::Reals search_maps = {}) {
    static_assert(std::is_invocable_r_v<void,Func,o::Mesh&,ParticleStructure<ParticleType>*,
        SearchInteger<ParticleType>&,SearchInteger<ParticleType>&,
        SearchInteger<ParticleType>&,SearchInteger<ParticleType>&,
        SearchPoint<ParticleType>&,SearchInteger<ParticleType>&,Origin,Target>,
        "Search callback must accept the existing batch field arguments");
    detail::require_particle_field(ptcls,x_ps_orig);
    detail::require_particle_field(ptcls,x_ps_tgt);
    detail::require_particle_field(ptcls,pids);
    const SearchStorage<ParticleType> storage(ptcls);
    const bool initialize_parents=!elem_ids.isAllocated();
    const bool initialize_done=!ptcl_done.isAllocated();
    if(initialize_parents)elem_ids=storage.element;
    if(initialize_done)ptcl_done=storage.done;
    if(!next_element.isAllocated())next_element=storage.next;
    if(!lastExit.isAllocated())lastExit=storage.last_exit;
    if(requireIntersection){
      if(!inter_faces.isAllocated())inter_faces=storage.face;
      if(!inter_points.isAllocated())inter_points=storage.point;
    }
    detail::require_particle_field(ptcls,elem_ids);
    detail::require_particle_field(ptcls,next_element);
    detail::require_particle_field(ptcls,lastExit);
    detail::require_particle_field(ptcls,ptcl_done);
    detail::require_particle_field(ptcls,inter_faces,true);
    detail::require_particle_field(ptcls,inter_points,true);
    const auto options=search_geometry_options(func);
    auto crossing=options.points==SearchPointOutput::none?SearchPoint<ParticleType>{}:
        (requireIntersection||options.points==SearchPointOutput::boundary?inter_points:storage.crossing);
    // Preserve existing batch callbacks and their argument types. Their kernels
    // may continue using generic handles; the tracing kernels use native fields.
    SearchBatchCallback<ParticleType,Func,Origin,Target> invoke{mesh,ptcls,func,
        elem_ids,next_element,inter_faces,lastExit,crossing,ptcl_done,x_ps_orig,x_ps_tgt};
    return with_backend(ptcls,[&](auto& backend){
      using Backend=std::decay_t<decltype(backend)>;
      constexpr bool cabana=detail::CabanaSearchBackend<Backend>::value;
      auto origin=detail::native_search_field<cabana>(x_ps_orig);
      auto target=detail::native_search_field<cabana>(x_ps_tgt);
      auto ids=detail::native_search_field<cabana>(pids);
      auto elements=detail::native_search_field<cabana>(elem_ids);
      auto next=detail::native_search_field<cabana>(next_element);
      auto faces=detail::native_search_field<cabana>(inter_faces);
      auto points=detail::native_search_field<cabana>(inter_points);
      auto exits=detail::native_search_field<cabana>(lastExit);
      auto done=detail::native_search_field<cabana>(ptcl_done);
      const detail::NativeSearchStorage<Backend> native_storage(backend);
      return trace_particle_through_mesh_native_dim<Dim>(mesh,&backend,origin,target,ids,
          elements,next,requireIntersection,faces,points,exits,looplimit,debug,func,
          elmArea,done,given_tol,search_maps,native_storage,initialize_parents,
          initialize_done,invoke);
    });
  }

  template <class ParticleType, typename Origin, typename SegmentInt, typename Func, typename Target>
  bool trace_particle_through_mesh(o::Mesh& mesh, ParticleStructure<ParticleType>* ptcls,
                   Origin x_ps_orig, Target x_ps_tgt, SegmentInt pids,
                   SearchInteger<ParticleType>& elem_ids,
                   SearchInteger<ParticleType>& next_element,
                   bool requireIntersection,
                   SearchInteger<ParticleType>& inter_faces,
                   SearchPoint<ParticleType>& inter_points,
                   SearchInteger<ParticleType>& lastExit,
                   int looplimit,
                   bool debug,
                   Func& func,
                   o::Reals& elmArea,
                   SearchInteger<ParticleType>& ptcl_done,
                   std::optional<o::Real> given_tol = std::nullopt,
                   o::Reals search_maps = {}) {
    if (mesh.dim() == 2) return trace_particle_through_mesh_dim<2>(mesh, ptcls, x_ps_orig, x_ps_tgt, pids, elem_ids, next_element, requireIntersection, inter_faces, inter_points, lastExit, looplimit, debug, func, elmArea, ptcl_done, given_tol, search_maps);
    OMEGA_H_CHECK(mesh.dim() == 3);
    return trace_particle_through_mesh_dim<3>(mesh, ptcls, x_ps_orig, x_ps_tgt, pids, elem_ids, next_element, requireIntersection, inter_faces, inter_points, lastExit, looplimit, debug, func, elmArea, ptcl_done, given_tol, search_maps);
  }

  // Compatibility policy: closed-element completion precedes boundary removal.
  // Geometry writes public coordinates only when the segment exits the mesh.
  template <class ParticleType, typename Origin>
  struct LegacySurfaceIntersection {
    o::Write<o::LO> failures;
    int dimension;
    LegacySearchKind kind;

    template <typename Target>
    void operator()(o::Mesh& mesh, ParticleStructure<ParticleType>* particles,
        SearchInteger<ParticleType>& elements, SearchInteger<ParticleType>& next,
        SearchInteger<ParticleType>& faces, SearchInteger<ParticleType>& exits,
        SearchPoint<ParticleType>&, SearchInteger<ParticleType>& done, Origin, Target) const {
      const auto options = search_geometry_options(*this);
      if (dimension == 2)
        apply_search_advance<2>(mesh,particles,elements,next,faces,exits,done,options);
      else apply_search_advance<3>(mesh,particles,elements,next,faces,exits,done,options);
    }
  };

  template <class ParticleType, typename Origin>
  SearchGeometryOptions search_geometry_options(
      const LegacySurfaceIntersection<ParticleType, Origin>& policy) {
    return {true, policy.kind, policy.dimension == 3 ?
        SearchPointOutput::boundary : SearchPointOutput::none,
        SearchAdvanceMode::legacy,policy.failures,false};
  }

  template <class ParticleType, typename Origin, typename Target, typename Ids>
  bool search_mesh_legacy(o::Mesh& mesh, ParticleStructure<ParticleType>* particles,
      Origin origin, Target target, Ids ids, SearchInteger<ParticleType>& elements,
      SearchPoint<ParticleType>& points, SearchInteger<ParticleType>& faces,
      LegacySearchKind kind, int looplimit, int debug) {
    const SearchStorage<ParticleType> storage(particles);
    if (mesh.dim()==3) {
      const bool reset_points=!points.isAllocated(),reset_faces=!faces.isAllocated();
      if(reset_points)points=storage.point;
      if(reset_faces)faces=storage.face;
      auto initialize=PS_LAMBDA(int,int pid,bool mask){
        if(!mask)return;
        if(reset_points)for(int d=0;d<3;++d)points(pid,d)=0;
        if(reset_faces)faces(pid)=-1;
      };
      parallel_for(particles,initialize,"legacy_search_outputs");
    }
    o::Write<o::LO> failures(1,0);
    LegacySurfaceIntersection<ParticleType,Origin> policy{failures,mesh.dim(),kind};
    auto areas = measure_elements_real(&mesh);
    SearchInteger<ParticleType> next, exits, done;
    const bool found = trace_particle_through_mesh(mesh,particles,origin,target,ids,
        elements,next,false,faces,points,exits,looplimit,debug,policy,areas,done);
    const auto count = o::HostRead<o::LO>(failures)[0];
    if (count) printError("ERROR: %d particle searches found no exit while the target was outside the element.\n",count);
    return found && count == 0;
  }

  template <typename ParticleType, typename Segment3d>
  struct RemoveParticleOnGeometricModelExit {
    RemoveParticleOnGeometricModelExit(o::Mesh&, bool requireIntersection)
        : requireIntersection_(requireIntersection) {}

    friend SearchGeometryOptions search_geometry_options(
        const RemoveParticleOnGeometricModelExit& policy) {
      return {false, LegacySearchKind::two_dimensional, policy.requireIntersection_ ?
          SearchPointOutput::all : SearchPointOutput::none,
          SearchAdvanceMode::remove_on_exit,{},policy.requireIntersection_};
    }

    template <typename Target>
    void operator()(o::Mesh& mesh, ParticleStructure<ParticleType>* particles,
        SearchInteger<ParticleType>& elements, SearchInteger<ParticleType>& next,
        SearchInteger<ParticleType>& faces, SearchInteger<ParticleType>& exits,
        SearchPoint<ParticleType>&, SearchInteger<ParticleType>& done, Segment3d, Target) const {
      const auto options = search_geometry_options(*this);
      if (mesh.dim() == 2)
        apply_search_advance<2>(mesh,particles,elements,next,faces,exits,done,options);
      else apply_search_advance<3>(mesh,particles,elements,next,faces,exits,done,options);
    }

    private:
    bool requireIntersection_;
  };

  template <class ParticleType, typename Origin, typename SegmentInt, typename Target>
  bool search_mesh(o::Mesh& mesh, ParticleStructure<ParticleType>* ptcls,
                   Origin x_ps_orig, Target x_ps_tgt, SegmentInt pids,
                   SearchInteger<ParticleType>& elem_ids,
                   bool requireIntersection,
                   SearchInteger<ParticleType>& inter_faces,
                   SearchPoint<ParticleType>& inter_points,
                   int looplimit,
                   int debug) {
    RemoveParticleOnGeometricModelExit<ParticleType, Origin> native_handler(mesh, requireIntersection);
    o::Reals elmArea = measure_elements_real(&mesh);
    SearchInteger<ParticleType> lastExit;
    SearchInteger<ParticleType> next_element;
    SearchInteger<ParticleType> ptcl_done;
    return trace_particle_through_mesh(mesh, ptcls, x_ps_orig, x_ps_tgt, pids, elem_ids, next_element, requireIntersection,
                           inter_faces, inter_points, lastExit, looplimit, debug, native_handler, elmArea, ptcl_done);
  }
}
#endif
