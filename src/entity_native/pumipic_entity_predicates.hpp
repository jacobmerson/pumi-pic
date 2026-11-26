#ifndef PUMIPIC_NATIVE_GEOMETRY_PREDICATES_HPP
#define PUMIPIC_NATIVE_GEOMETRY_PREDICATES_HPP

#include <Kokkos_Core.hpp>
#include <Kokkos_BitManipulation.hpp>
#include <ppAssert.h>
#include <cstdint>

#ifdef __FAST_MATH__
#error "Entity predicates require arithmetic without fast-math reassociation"
#endif

namespace pumipic { namespace detail { namespace native_geometry { namespace bounded {

// These polynomial predicates operate on the original binary64 coordinates
// and physical tolerance. Nonzero operands must be in [2^-100,2^100]. The
// highest polynomial degree is six, so intermediates avoid under/overflow.
KOKKOS_INLINE_FUNCTION bool supported(double x) {
  return Kokkos::isfinite(x)&&(x==0||(Kokkos::abs(x)>=0x1p-100&&Kokkos::abs(x)<=0x1p100));
}

KOKKOS_INLINE_FUNCTION int binary_exponent(double value){
  return int((Kokkos::bit_cast<std::uint64_t>(value)>>52)&2047);
}

KOKKOS_INLINE_FUNCTION bool binary_gap_certifies(double gap,int threshold,bool zero_delta){
  const int eg=binary_exponent(gap);
  return gap>0&&eg>0&&eg<2047&&(zero_delta||eg>=threshold);
}

// A conservative shortcut for a cached 2D segment. The supplied weight
// exponent bounds both linear-form errors; a gap must exceed twice their
// power-of-two envelope. Return -1 to request the ordinary bound/fallback.
template<class V>
KOKKOS_INLINE_FUNCTION int segment_gap_filter(const V& delta,double u,double v,
    double lower_distance,double upper_distance,double lower_norm,int weight_exponent){
  const int ed=Kokkos::max(binary_exponent(delta[0]),binary_exponent(delta[1]));
  const int threshold=weight_exponent+ed+4-1023;
  const double cross=u*delta[1]-v*delta[0];
  if(binary_gap_certifies(Kokkos::abs(cross)-upper_distance,threshold,ed==0))return 0;
  if(binary_gap_certifies(lower_distance-Kokkos::abs(cross),threshold,ed==0)){
    const double projection=u*delta[0]+v*delta[1];
    if(binary_gap_certifies(projection,threshold,ed==0)&&
        binary_gap_certifies(lower_norm-projection,threshold,ed==0))return 1;
  }
  return -1;
}

struct Ball {
  double value=0,error=0;
  KOKKOS_INLINE_FUNCTION Ball()=default;
  KOKKOS_INLINE_FUNCTION explicit Ball(double x):value(x){}
  KOKKOS_INLINE_FUNCTION Ball(double x,double e):value(x),error(e){}
};
KOKKOS_INLINE_FUNCTION Ball operator+(Ball a,Ball b) {
  const double v=a.value+b.value;
  return {v,(a.error+b.error+0x1p-51*Kokkos::abs(v))*(1+0x1p-49)};
}
KOKKOS_INLINE_FUNCTION Ball operator-(Ball a,Ball b) {return a+Ball(-b.value,b.error);}
KOKKOS_INLINE_FUNCTION Ball operator*(Ball a,Ball b) {
  const double v=a.value*b.value;
  return {v,(Kokkos::abs(a.value)*b.error+Kokkos::abs(b.value)*a.error+
      a.error*b.error+0x1p-51*Kokkos::abs(v))*(1+0x1p-48)};
}
KOKKOS_INLINE_FUNCTION int sign(Ball a) {
  if(!Kokkos::isfinite(a.value)||!Kokkos::isfinite(a.error))return 2;
  if(a.value>a.error)return 1;
  if(a.value < -a.error)return -1;
  return a.value==0&&a.error==0?0:2;
}

// Signed dyadic integer, with a separate binary exponent. Binary64 operands
// in the supported range have exponents >=-152 and magnitudes <=2^100.
// Degree-six expressions span fewer than 1600 bits, including summation
// carries. 2048 bits leave margin; every capacity assumption is asserted.
// Only the uncertain branch calls this arithmetic, through a non-inlined
// function. No particle state or scratch arrays are allocated outside the DS.
struct Exact {
  static constexpr int capacity=64;
  std::uint32_t words[capacity];
  int size=0,exponent=0,polarity=0;
  KOKKOS_INLINE_FUNCTION Exact()=default;
  KOKKOS_INLINE_FUNCTION Exact(const Exact& other):size(other.size),exponent(other.exponent),polarity(other.polarity){
    for(int i=0;i<size;++i)words[i]=other.words[i];
  }
  KOKKOS_INLINE_FUNCTION Exact& operator=(const Exact& other){
    size=other.size;exponent=other.exponent;polarity=other.polarity;
    for(int i=0;i<size;++i)words[i]=other.words[i];return *this;
  }
  KOKKOS_INLINE_FUNCTION explicit Exact(double x) {
    PS_ALWAYS_ASSERT(supported(x));
    if(x==0)return;
    const auto bits=Kokkos::bit_cast<std::uint64_t>(x);
    const std::uint64_t mantissa=(bits&0x000fffffffffffffull)|0x0010000000000000ull;
    exponent=int((bits>>52)&2047)-1023-52;polarity=(bits>>63)?-1:1;
    words[0]=std::uint32_t(mantissa);words[1]=std::uint32_t(mantissa>>32);size=2;
  }
  KOKKOS_INLINE_FUNCTION void trim(){while(size&&words[size-1]==0)--size;if(!size){polarity=0;exponent=0;}}
};
KOKKOS_INLINE_FUNCTION int sign(const Exact& a){return a.polarity;}
KOKKOS_INLINE_FUNCTION std::uint32_t aligned_word(const Exact& a,int exponent,int index) {
  if(!a.size)return 0;
  const int shift=a.exponent-exponent,whole=shift/32,bits=shift%32,k=index-whole;
  std::uint32_t result=k>=0&&k<a.size?a.words[k]<<bits:0;
  if(bits&&k>0&&k<=a.size)result|=a.words[k-1]>>(32-bits);
  return result;
}
KOKKOS_INLINE_FUNCTION Exact operator+(const Exact& a,const Exact& b) {
  if(!a.size)return b;if(!b.size)return a;
  Exact r;r.exponent=Kokkos::min(a.exponent,b.exponent);
  const int na=a.size+(a.exponent-r.exponent+31)/32,nb=b.size+(b.exponent-r.exponent+31)/32;
  const int n=Kokkos::max(na,nb);PS_ALWAYS_ASSERT(n<Exact::capacity);
  if(a.polarity==b.polarity){
    std::uint64_t carry=0;r.polarity=a.polarity;
    for(int i=0;i<n;++i){const std::uint64_t v=std::uint64_t(aligned_word(a,r.exponent,i))+aligned_word(b,r.exponent,i)+carry;r.words[i]=std::uint32_t(v);carry=v>>32;}
    r.size=n;if(carry)r.words[r.size++]=std::uint32_t(carry);
  }else{
    int comparison=0;
    for(int i=n-1;i>=0&&!comparison;--i){const auto x=aligned_word(a,r.exponent,i),y=aligned_word(b,r.exponent,i);comparison=(x>y)-(x<y);}
    if(!comparison)return Exact();
    const Exact& large=comparison>0?a:b;const Exact& small=comparison>0?b:a;
    r.polarity=large.polarity;std::uint64_t borrow=0;
    for(int i=0;i<n;++i){const std::uint64_t x=aligned_word(large,r.exponent,i),y=std::uint64_t(aligned_word(small,r.exponent,i))+borrow;r.words[i]=std::uint32_t(x-y);borrow=x<y;}
    PS_ALWAYS_ASSERT(!borrow);r.size=n;
  }
  r.trim();return r;
}
KOKKOS_INLINE_FUNCTION Exact operator-(const Exact& a,const Exact& b){Exact minus=b;minus.polarity=-minus.polarity;return a+minus;}
KOKKOS_INLINE_FUNCTION Exact operator*(const Exact& a,const Exact& b){
  Exact r;if(!a.size||!b.size)return r;
  PS_ALWAYS_ASSERT(a.size+b.size<=Exact::capacity);
  r.exponent=a.exponent+b.exponent;r.polarity=a.polarity*b.polarity;r.size=a.size+b.size;
  for(int i=0;i<r.size;++i)r.words[i]=0;
  for(int i=0;i<a.size;++i){
    std::uint64_t carry=0;
    for(int j=0;j<b.size;++j){const std::uint64_t v=std::uint64_t(a.words[i])*b.words[j]+r.words[i+j]+carry;r.words[i+j]=std::uint32_t(v);carry=v>>32;}
    r.words[i+b.size]=std::uint32_t(carry);
  }
  r.trim();return r;
}

template<class T,int Dim> struct Vector {T data[Dim];KOKKOS_INLINE_FUNCTION T& operator[](int i){return data[i];}KOKKOS_INLINE_FUNCTION const T& operator[](int i)const{return data[i];}};
template<class T,int Dim,class V>
KOKKOS_INLINE_FUNCTION Vector<T,Dim> difference(const V& a,const V& b){Vector<T,Dim> r;for(int d=0;d<Dim;++d)r[d]=T(a[d])-T(b[d]);return r;}
template<class T,int Dim>
KOKKOS_INLINE_FUNCTION T dot(const Vector<T,Dim>& a,const Vector<T,Dim>& b){T r;for(int d=0;d<Dim;++d)r=r+a[d]*b[d];return r;}
template<class T>
KOKKOS_INLINE_FUNCTION Vector<T,3> cross(const Vector<T,3>& a,const Vector<T,3>& b){Vector<T,3> r;for(int d=0;d<3;++d)r[d]=a[(d+1)%3]*b[(d+2)%3]-a[(d+2)%3]*b[(d+1)%3];return r;}
// Return 1/0 for within/outside and -1 when the floating filter is uncertain.
template<class T,int Dim,class V>
KOKKOS_INLINE_FUNCTION int vertex_test(const V& x,const V& a,double tau){const auto w=difference<T,Dim>(x,a);const int s=sign(dot(w,w)-T(tau)*T(tau));return s==2?-1:int(s<=0);}
template<class T,int Dim,class V>
KOKKOS_INLINE_FUNCTION int edge_test(const V& x,const V& a,const V& b,double tau){
  const auto w=difference<T,Dim>(x,a),u=difference<T,Dim>(b,a);const auto uu=dot(u,u),wu=dot(w,u);
  const int first=sign(wu);if(first==2)return -1;if(first<=0)return vertex_test<T,Dim>(x,a,tau);
  const int last=sign(wu-uu);if(last==2)return -1;if(last>=0)return vertex_test<T,Dim>(x,b,tau);
  T area2;
  if constexpr(Dim==2){const T area=w[0]*u[1]-w[1]*u[0];area2=area*area;}
  else{const auto area=cross(w,u);area2=dot(area,area);}
  const int s=sign(area2-T(tau)*T(tau)*uu);return s==2?-1:int(s<=0);
}
template<class T,class V>
KOKKOS_INLINE_FUNCTION int face_test(const V& x,const V& a,const V& b,const V& c,double tau){
  const auto w=difference<T,3>(x,a),u=difference<T,3>(b,a),v=difference<T,3>(c,a);
  const auto normal=cross(u,v);const auto nn=dot(normal,normal),wn=dot(w,normal);
  const int rank=sign(nn);
  if(rank==2)return -1;
  if(rank==0){
    const int ab=edge_test<T,3>(x,a,b,tau),bc=edge_test<T,3>(x,b,c,tau),ca=edge_test<T,3>(x,c,a,tau);
    if(ab==1||bc==1||ca==1)return 1;return ab<0||bc<0||ca<0?-1:0;
  }
  const int plane=sign(wn*wn-T(tau)*T(tau)*nn);if(plane==2)return -1;if(plane>0)return 0;
  const auto s=dot(cross(w,v),normal),t=dot(cross(u,w),normal);
  const int ss=sign(s),st=sign(t),sr=sign(nn-s-t);
  if(ss!=2&&st!=2&&sr!=2&&ss>=0&&st>=0&&sr>=0)return 1;
  // The closest point of an exterior projection lies on the closed boundary.
  // Checking edges also resolves an uncertain projection without guessing it.
  const int ab=edge_test<T,3>(x,a,b,tau),bc=edge_test<T,3>(x,b,c,tau),ca=edge_test<T,3>(x,c,a,tau);
  if(ab==1||bc==1||ca==1)return 1;
  return ss==2||st==2||sr==2||ab<0||bc<0||ca<0?-1:0;
}
template<class T,int Dim,class V>
KOKKOS_INLINE_FUNCTION int inside_test(const V& x,const V& a,const V& b,const V& c,const V& d){
  const auto u=difference<T,Dim>(b,a),v=difference<T,Dim>(c,a),q=difference<T,Dim>(x,a);
  T determinant,numerators[Dim+1];
  if constexpr(Dim==2){
    determinant=u[0]*v[1]-u[1]*v[0];
    numerators[1]=q[0]*v[1]-q[1]*v[0];numerators[2]=u[0]*q[1]-u[1]*q[0];
  }else{
    const auto w=difference<T,Dim>(d,a);
    determinant=dot(u,cross(v,w));numerators[1]=dot(q,cross(v,w));
    numerators[2]=dot(u,cross(q,w));numerators[3]=dot(u,cross(v,q));
  }
  const int orientation=sign(determinant);if(orientation==2||orientation==0)return -1;
  numerators[0]=determinant;for(int k=1;k<=Dim;++k)numerators[0]=numerators[0]-numerators[k];
  bool uncertain=false;
  for(int k=0;k<=Dim;++k){const int s=sign(numerators[k]);uncertain|=s==2;if(s!=2&&s*orientation<0)return 0;}
  return uncertain?-1:1;
}
#if defined(__CUDACC__) || defined(__HIPCC__)
#define PUMIPIC_ENTITY_NOINLINE __noinline__
#else
#define PUMIPIC_ENTITY_NOINLINE __attribute__((noinline))
#endif
template<int EntityDim,int Dim,class V>
KOKKOS_FUNCTION PUMIPIC_ENTITY_NOINLINE bool exact_within(const V& x,const V& a,const V& b,const V& c,double tau){
  if constexpr(EntityDim==0)return vertex_test<Exact,Dim>(x,a,tau)==1;
  if constexpr(EntityDim==1)return edge_test<Exact,Dim>(x,a,b,tau)==1;
  if constexpr(EntityDim==2)return face_test<Exact>(x,a,b,c,tau)==1;
}
template<int Dim,class V>
KOKKOS_FUNCTION PUMIPIC_ENTITY_NOINLINE bool exact_inside(const V& x,const V& a,const V& b,const V& c,const V& d){
  const int result=inside_test<Exact,Dim>(x,a,b,c,d);PS_ALWAYS_ASSERT(result>=0);return result==1;
}
#undef PUMIPIC_ENTITY_NOINLINE

template<int EntityDim,int Dim,class V>
KOKKOS_INLINE_FUNCTION bool within(const V& x,const V& a,const V& b,const V& c,double tau){
  int result;
  if constexpr(EntityDim==0)result=vertex_test<Ball,Dim>(x,a,tau);
  if constexpr(EntityDim==1)result=edge_test<Ball,Dim>(x,a,b,tau);
  if constexpr(EntityDim==2)result=face_test<Ball>(x,a,b,c,tau);
  return result>=0?result==1:exact_within<EntityDim,Dim>(x,a,b,c,tau);
}

template<int Dim,class V>
KOKKOS_INLINE_FUNCTION bool inside(const V& x,const V& a,const V& b,const V& c,const V& d){
  const int result=inside_test<Ball,Dim>(x,a,b,c,d);
  return result>=0?result==1:exact_inside<Dim>(x,a,b,c,d);
}

}}}} // namespace pumipic::detail::entity::bounded
#endif
