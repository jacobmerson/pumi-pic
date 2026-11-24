#include "search_reference.hpp"
#include <Omega_h_build.hpp>
#include <pumipic_adjacency.hpp>
#include <limits>
#include <string>

namespace o=Omega_h;
namespace p=pumipic;

template <int Dim>
int run(o::Library& library) {
  struct Geometry { const char* name; double scale,offset,aspect; };
  const std::array<Geometry,7> geometries{{{"unit",1,0,1},
      {"small",1e-8,0,1},{"large",1e8,0,1},{"translated",1,1e12,1},
      {"far-small",0.01,1e9,1},{"sliver",1,0,1e-4},
      {"ill-conditioned",1,0,1e-7}}};
  const std::array<double,17> offsets{{-0.5,-1e-3,-2e-6,-1.0001e-6,-0.9999e-6,
      -1e-8,-1e-10,0,1e-10,1e-8,0.9999e-6,1.0001e-6,2e-6,1e-3,0.1,0.2,0.5}};
  int failures=0;
  for (const auto& geometry:geometries) {
    Cell cell{};
    cell[1][0]=1;
    cell[2][0]=0.3;cell[2][1]=1;
    if constexpr(Dim==3) {cell[3][0]=0.2;cell[3][1]=0.1;cell[3][2]=1;}
    o::HostWrite<o::Real> hc(Dim*(Dim+1));
    o::HostWrite<o::LO> hv(Dim+1);
    for (int v=0;v<=Dim;++v) {
      hv[v]=v;
      for (int d=0;d<Dim;++d) {
        cell[v][d]=geometry.offset+geometry.scale*cell[v][d]*(d==Dim-1?geometry.aspect:1);
        hc[Dim*v+d]=cell[v][d];
      }
    }
    o::Mesh mesh(&library);mesh.set_comm(library.self());
    o::build_from_elems_and_coords(&mesh,OMEGA_H_SIMPLEX,Dim,
        o::LOs(o::Write<o::LO>(hv)),o::Reals(o::Write<o::Real>(hc)));
    std::vector<Point> queries;
    for (int face=0;face<=Dim;++face) for (double offset:offsets) {
      Point point{};
      for (int d=0;d<Dim;++d) {
        long double coordinate=0;
        for (int v=0;v<=Dim;++v)
          coordinate+=(v==face?offset:(1-offset)/Dim)*static_cast<long double>(cell[v][d]);
        point[d]=static_cast<double>(coordinate);
      }
      queries.push_back(point);
    }
    for (int v=0;v<=Dim;++v) {
      queries.push_back(cell[v]);
      for (int w=v+1;w<=Dim;++w) {
        Point point{};
        for (int d=0;d<Dim;++d) point[d]=(cell[v][d]+cell[w][d])/2;
        queries.push_back(point);
      }
    }
    for (double exceptional:{std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),-std::numeric_limits<double>::infinity()}) {
      Point point{};point[0]=exceptional;queries.push_back(point);
    }
    o::HostWrite<o::Real> hq(Dim*queries.size());
    for (int i=0;i<static_cast<int>(queries.size());++i)
      for (int d=0;d<Dim;++d) hq[Dim*i+d]=queries[i][d];
    const o::Reals points=o::Write<o::Real>(hq);
    const auto maps=p::compute_search_maps(mesh);
    o::Write<o::LO> locations(queries.size());
    o::parallel_for(locations.size(),OMEGA_H_LAMBDA(int i) {
      o::Vector<Dim> point;
      for (int d=0;d<Dim;++d) point[d]=points[Dim*i+d];
      locations[i]=p::search_map_location<Dim>(maps,0,point);
    });
    const o::HostRead<o::LO> results(locations);
    int counts[3]{};
    for (int i=0;i<static_cast<int>(queries.size());++i) {
      const int actual=results[i];
      bool finite=true;
      for (int d=0;d<Dim;++d) finite &= std::isfinite(queries[i][d]);
      bool correct=actual>=-1 && actual<=1;
      if (!finite) correct &= actual==0;
      else {
        const auto b=coordinates(cell,queries[i],Dim);
        bool inside=true,outside=false;
        for (int v=0;v<=Dim;++v) {inside &= b[v]>0;outside |= b[v]<0;}
        if (actual==1) correct &= inside;
        if (actual==-1) correct &= outside;
      }
      if (!correct) {
        std::fprintf(stderr,"MAP_CERTIFICATION_ERROR dim=%d geometry=%s case=%d result=%d point=(%.17g,%.17g,%.17g)\n",
            Dim,geometry.name,i,actual,queries[i][0],queries[i][1],queries[i][2]);
        ++failures;
      }
      if (actual>=-1 && actual<=1) ++counts[actual+1];
    }
    // Ensure the ordinary-cell corpus exercises both shortcuts and fallback;
    // a disabled cache must not make this test pass vacuously.
    if (std::string(geometry.name)=="unit")
      for (int count:counts) if (!count) ++failures;
    std::printf("MAP_CERTIFICATION dim=%d geometry=%s outside=%d fallback=%d inside=%d\n",
        Dim,geometry.name,counts[0],counts[1],counts[2]);
  }
  return failures?1:0;
}

int main(int argc,char** argv) {
  o::Library library(&argc,&argv);
  if (argc!=2) return 2;
  const int dim=std::stoi(argv[1]);
  return dim==2?run<2>(library):dim==3?run<3>(library):2;
}
