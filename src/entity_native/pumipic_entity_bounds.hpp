#ifndef PUMIPIC_ENTITY_NATIVE_BOUNDS_HPP
#define PUMIPIC_ENTITY_NATIVE_BOUNDS_HPP

#include <Kokkos_Core.hpp>
#include <limits>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "Entity bounds require IEEE arithmetic without fast-math reassociation"
#endif

namespace pumipic { namespace entity_native { namespace proof {

// Ordinary binary64 outward enclosures. An unbounded result is a failed
// certificate, never a geometric sign or permission to advance a particle.
KOKKOS_INLINE_FUNCTION double infinity() {
  return Kokkos::Experimental::infinity_v<double>;
}
KOKKOS_INLINE_FUNCTION double down(double x) { return Kokkos::nextafter(x,-infinity()); }
KOKKOS_INLINE_FUNCTION double up(double x) { return Kokkos::nextafter(x,infinity()); }

struct Interval {
  double lo=0,hi=0;
  KOKKOS_INLINE_FUNCTION Interval()=default;
  KOKKOS_INLINE_FUNCTION explicit Interval(double x):lo(x),hi(x){}
  KOKKOS_INLINE_FUNCTION Interval(double a,double b):lo(a),hi(b){}
  KOKKOS_INLINE_FUNCTION bool finite()const {
    return Kokkos::isfinite(lo)&&Kokkos::isfinite(hi)&&lo<=hi;
  }
  KOKKOS_INLINE_FUNCTION bool contains_zero()const { return lo<=0&&hi>=0; }
  KOKKOS_INLINE_FUNCTION double width()const { return finite()?up(hi-lo):infinity(); }
};
KOKKOS_INLINE_FUNCTION Interval unknown() { return {-infinity(),infinity()}; }
KOKKOS_INLINE_FUNCTION Interval operator-(Interval a) { return {-a.hi,-a.lo}; }
KOKKOS_INLINE_FUNCTION Interval operator+(Interval a,Interval b) {
  if(!a.finite()||!b.finite())return unknown();
  return {down(a.lo+b.lo),up(a.hi+b.hi)};
}
KOKKOS_INLINE_FUNCTION Interval operator-(Interval a,Interval b) { return a+(-b); }
KOKKOS_INLINE_FUNCTION Interval operator*(Interval a,Interval b) {
  if(!a.finite()||!b.finite())return unknown();
  const double p=a.lo*b.lo,q=a.lo*b.hi,r=a.hi*b.lo,s=a.hi*b.hi;
  return {down(Kokkos::min(Kokkos::min(p,q),Kokkos::min(r,s))),
          up(Kokkos::max(Kokkos::max(p,q),Kokkos::max(r,s)))};
}
KOKKOS_INLINE_FUNCTION Interval operator/(Interval a,Interval b) {
  if(!b.finite()||b.contains_zero())return unknown();
  return a*Interval(down(1/b.hi),up(1/b.lo));
}
KOKKOS_INLINE_FUNCTION Interval square(Interval a) {
  if(!a.finite())return unknown();
  const double p=a.lo*a.lo,q=a.hi*a.hi;
  return {a.contains_zero()?0.:Kokkos::max(0.,down(Kokkos::min(p,q))),up(Kokkos::max(p,q))};
}
KOKKOS_INLINE_FUNCTION Interval sqrt(Interval a) {
  if(!a.finite()||a.lo<0)return unknown();
  return {Kokkos::max(0.,down(Kokkos::sqrt(a.lo))),up(Kokkos::sqrt(a.hi))};
}
KOKKOS_INLINE_FUNCTION Interval absolute(Interval a) {
  if(!a.finite())return unknown();
  return {a.contains_zero()?0.:Kokkos::min(Kokkos::abs(a.lo),Kokkos::abs(a.hi)),
          Kokkos::max(Kokkos::abs(a.lo),Kokkos::abs(a.hi))};
}
KOKKOS_INLINE_FUNCTION Interval minimum(Interval a,Interval b) {
  if(!a.finite()||!b.finite())return unknown();
  return {Kokkos::min(a.lo,b.lo),Kokkos::min(a.hi,b.hi)};
}

template<int Dim> struct Vector {
  Interval x[Dim];
  KOKKOS_INLINE_FUNCTION Interval& operator[](int d){return x[d];}
  KOKKOS_INLINE_FUNCTION const Interval& operator[](int d)const{return x[d];}
};
template<int Dim,class A,class B>
KOKKOS_INLINE_FUNCTION Vector<Dim> difference(const A& a,const B& b) {
  Vector<Dim> v;for(int d=0;d<Dim;++d)v[d]=Interval(a[d])-Interval(b[d]);return v;
}
template<int Dim>
KOKKOS_INLINE_FUNCTION Vector<Dim> operator-(const Vector<Dim>& a,const Vector<Dim>& b) {
  Vector<Dim> v;for(int d=0;d<Dim;++d)v[d]=a[d]-b[d];return v;
}
template<int Dim>
KOKKOS_INLINE_FUNCTION Vector<Dim> operator*(Interval t,const Vector<Dim>& a) {
  Vector<Dim> v;for(int d=0;d<Dim;++d)v[d]=t*a[d];return v;
}
template<int Dim>
KOKKOS_INLINE_FUNCTION Interval dot(const Vector<Dim>& a,const Vector<Dim>& b) {
  Interval v;for(int d=0;d<Dim;++d)v=v+a[d]*b[d];return v;
}
template<int Dim>
KOKKOS_INLINE_FUNCTION Interval norm(const Vector<Dim>& a) {
  Interval v;for(int d=0;d<Dim;++d)v=v+square(a[d]);
  // Adding nonnegative terms can round the lower bound below zero.
  v.lo=Kokkos::max(0.,v.lo);return sqrt(v);
}
KOKKOS_INLINE_FUNCTION Vector<3> cross(const Vector<3>& a,const Vector<3>& b) {
  Vector<3> v;for(int d=0;d<3;++d)v[d]=a[(d+1)%3]*b[(d+2)%3]-a[(d+2)%3]*b[(d+1)%3];return v;
}

// Preserve the original binary64 flight endpoints. No reconstructed world
// point, projection, or snapped point becomes the input to another predicate.
template<int Dim,class V>
KOKKOS_INLINE_FUNCTION Vector<Dim> relative_point(const V& origin,const V& destination,
    const V& anchor,double parameter) {
  if(parameter==0)return difference<Dim>(origin,anchor);
  if(parameter==1)return difference<Dim>(destination,anchor);
  const auto a=difference<Dim>(origin,anchor),v=difference<Dim>(destination,origin);
  Vector<Dim> x;for(int d=0;d<Dim;++d)x[d]=a[d]+Interval(parameter)*v[d];return x;
}

template<int Dim>
KOKKOS_INLINE_FUNCTION Interval edge_distance(const Vector<Dim>& point,
    const Vector<Dim>& edge) {
  const auto denominator=dot(edge,edge);
  if(denominator.lo<=0)return unknown();
  auto s=dot(point,edge)/denominator;
  if(!s.finite())return unknown();
  s.lo=Kokkos::max(0.,Kokkos::min(1.,s.lo));
  s.hi=Kokkos::max(0.,Kokkos::min(1.,s.hi));
  return norm(point-s*edge);
}

// Finite triangle distance, including an uncertain projection onto its
// boundary. In that case retain an enclosure; never choose a fabricated side.
KOKKOS_INLINE_FUNCTION Interval face_distance(const Vector<3>& x,
    const Vector<3>& u,const Vector<3>& v) {
  const auto uu=dot(u,u),uv=dot(u,v),vv=dot(v,v);
  const auto determinant=uu*vv-square(uv);
  if(determinant.lo<=0)return unknown();
  const auto xu=dot(x,u),xv=dot(x,v);
  const auto s=(vv*xu-uv*xv)/determinant,t=(uu*xv-uv*xu)/determinant;
  const auto sum=s+t;
  if(!s.finite()||!t.finite()||!sum.finite())return unknown();
  const auto normal=cross(u,v);
  const auto plane=absolute(dot(normal,x))/norm(normal);
  if(s.lo>=0&&t.lo>=0&&sum.hi<=1)return plane;
  const auto edges=minimum(minimum(edge_distance(x,u),edge_distance(x,v)),
      edge_distance(x-u,v-u));
  if(!plane.finite()||!edges.finite())return unknown();
  if(s.hi<0||t.hi<0||sum.lo>1)return edges;
  return {Kokkos::min(plane.lo,edges.lo),edges.hi};
}

enum class Admission { outside, admitted, unsupported };
KOKKOS_INLINE_FUNCTION Admission admit(Interval distance,double inner,double error) {
  if(!distance.finite()||!(inner>=0&&error>=0)||!Kokkos::isfinite(inner)||
      !Kokkos::isfinite(error))return Admission::unsupported;
  if(distance.lo>inner)return Admission::outside;
  if(distance.width()>2*error)return Admission::unsupported;
  return distance.lo<=inner?Admission::admitted:Admission::outside;
}

struct TetrahedronBounds {
  double diameter=0,altitude[4]{},minimum_altitude=0;
  bool valid=false;
};
template<class V>
KOKKOS_INLINE_FUNCTION TetrahedronBounds tetrahedron_bounds(const V* p) {
  TetrahedronBounds result;
  for(int i=0;i<4;++i)for(int j=i+1;j<4;++j){
    const auto length=norm(difference<3>(p[i],p[j]));
    if(!length.finite())return result;
    result.diameter=Kokkos::max(result.diameter,length.hi);
  }
  const auto determinant=dot(difference<3>(p[1],p[0]),
      cross(difference<3>(p[2],p[0]),difference<3>(p[3],p[0])));
  // Positive orientation is checked once, consistent with Omega_h topology.
  if(!determinant.finite()||determinant.lo<=0)return result;
  result.minimum_altitude=infinity();
  for(int opposite=0;opposite<4;++opposite){
    int ids[3],n=0;for(int i=0;i<4;++i)if(i!=opposite)ids[n++]=i;
    const auto normal=cross(difference<3>(p[ids[1]],p[ids[0]]),
        difference<3>(p[ids[2]],p[ids[0]]));
    const auto height=determinant/norm(normal);
    if(!height.finite()||height.lo<=0)return result;
    result.altitude[opposite]=height.lo;
    result.minimum_altitude=Kokkos::min(result.minimum_altitude,height.lo);
  }
  result.valid=true;return result;
}

}}} // namespace pumipic::entity_native::proof
#endif
