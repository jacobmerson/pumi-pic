#ifndef PUMIPIC_SEARCH_MAPS_HPP
#define PUMIPIC_SEARCH_MAPS_HPP
#include <Omega_h_mesh.hpp>
#include <Omega_h_for.hpp>
#include <Omega_h_shape.hpp>
namespace pumipic {
namespace o=Omega_h;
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


} // namespace pumipic
#endif
