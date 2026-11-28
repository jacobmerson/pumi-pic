#ifndef NATIVE_PERF_CORPUS_HPP
#define NATIVE_PERF_CORPUS_HPP
using V=std::array<double,3>;using LD=std::array<long double,3>;
LD sub(const V&a,const V&b){return {static_cast<long double>(a[0])-b[0],static_cast<long double>(a[1])-b[1],static_cast<long double>(a[2])-b[2]};}
long double determinant(const LD&a,const LD&b,const LD&c){return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0]);}
std::uint64_t mix(std::uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
double uniform(std::uint64_t x){return (double(mix(x)>>11)+.5)*0x1p-53;}
std::uint64_t bits(double x){std::uint64_t y;std::memcpy(&y,&x,8);return y;}
struct Oracle{bool box=false;double axes[3][3]{},lo[3]{},hi[3]{},guard=0,coordinate_scale=1,aspect=1;};
struct Ray{V a,b;int seed;double diameter;};
#include "walk_mesh.hpp"

template<class Function>void on_host(DS&particles,Function&&function){
 if constexpr(std::is_same<typename DS::memory_space,Kokkos::HostSpace>::value)function(particles);
 else{std::unique_ptr<typename DS::template Mirror<Kokkos::HostSpace>> mirror(particles.template copy<Kokkos::HostSpace>());function(*mirror);}
}
template<class Function>void modify_on_host(DS&particles,Function&&function){
 if constexpr(std::is_same<typename DS::memory_space,Kokkos::HostSpace>::value)function(particles);
 else{std::unique_ptr<typename DS::template Mirror<Kokkos::HostSpace>>mirror(particles.template copy<Kokkos::HostSpace>());function(*mirror);particles.copyParticleData(mirror.get());}
}

std::vector<int>parse_ints(const std::string&s){std::vector<int>out;std::stringstream in(s);std::string item;while(std::getline(in,item,','))out.push_back(std::stoi(item));return out;}
std::vector<double>parse_reals(const std::string&s){std::vector<double>out;std::stringstream in(s);std::string item;while(std::getline(in,item,','))out.push_back(std::stod(item));return out;}

#endif
