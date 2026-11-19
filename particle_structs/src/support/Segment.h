#pragma once

#include "MemberTypeLibraries.h"
#ifdef PP_ENABLE_CAB
  #include <Cabana_Core.hpp>
#endif
#include <type_traits>
#include <utility>
#include <ppAssert.h>

namespace pumipic {
  template<class Types,class Space> class ParticleStructure;
  template<class Types,class Space> class DPS;
  template<class Types,class Space> class CabM;
  template<class Type,class Device,class Memory,int VectorLength,int Stride> class Segment;

  namespace detail {
    template<int N> struct SegmentStrides {std::size_t strides_[N]={};};
    template<> struct SegmentStrides<0> {};
    template<class Access,bool Cabana> struct SegmentLayout {static constexpr bool left=false;};
    template<class Access> struct SegmentLayout<Access,false> {
      static constexpr bool left=std::is_same<typename Access::KView::array_layout,Kokkos::LayoutLeft>::value;
    };
  }

  // Borrowed metadata only: storage and allocation lifetime belong to the
  // particle structure. Keep layout constants known to the backend compiler.
  template<class Type,class Access,bool Cabana>
  class NativeSegment : private detail::SegmentStrides<Cabana?0:
      std::rank<Type>::value+(detail::SegmentLayout<Access,Cabana>::left?0:1)> {
    using value_type=typename BaseType<Type>::type;
    static constexpr int field_rank=std::rank<Type>::value;
    static constexpr bool left=detail::SegmentLayout<Access,Cabana>::left;
    value_type* data_=nullptr;
    std::size_t size_=0;
    const void* owner_=nullptr;

    template<std::size_t D,std::size_t... I>
    KOKKOS_FORCEINLINE_FUNCTION static constexpr std::size_t component_stride(std::index_sequence<I...>) {
      return Access::vector_length*((I>D?std::extent<Type,I>::value:1)*...*1);
    }
    template<std::size_t D>
    static void check_component_stride(const Access& access) {
      PS_ALWAYS_ASSERT(access.stride(D+2)==component_stride<D>(std::make_index_sequence<field_rank>{}));
    }
    template<std::size_t... D>
    static void check_component_strides(const Access& access,std::index_sequence<D...>) {
      (check_component_stride<D>(access),...);
    }
    template<std::size_t... D,class... Indices>
    KOKKOS_FORCEINLINE_FUNCTION static std::size_t component_offset(std::index_sequence<D...>,Indices... indices) {
      return ((std::size_t(indices)*component_stride<D>(std::make_index_sequence<field_rank>{}))+...+0);
    }
    NativeSegment(Access access,const void* owner):owner_(owner){
      if constexpr(Cabana){
        data_=access.data();size_=access.size();
        if(size_){
          PS_ALWAYS_ASSERT(access.stride(0)==Access::soa_stride&&access.stride(1)==1);
          check_component_strides(access,std::make_index_sequence<field_rank>{});
        }
      }else{
        const auto& view=access.view();
        data_=view.data();size_=view.extent(0);
        if constexpr(left){
          if(size_)PS_ALWAYS_ASSERT(view.stride(0)==1);
          if constexpr(field_rank>0)
            for(int d=0;d<field_rank;++d)this->strides_[d]=view.stride(d+1);
        }else for(int d=0;d<=field_rank;++d)this->strides_[d]=view.stride(d);
      }
    }
    template<class,class> friend class ParticleStructure;
    template<class,class> friend class DPS;
    template<class,class> friend class CabM;
    template<class,class,class,int,int> friend class Segment;
  public:
    using Base=typename BaseType<Type>::type;
    using ViewType=Access;
    NativeSegment()=default;
    bool belongs_to(const void* owner) const {return owner_==owner;}
    template<bool> NativeSegment native_segment() const {return *this;}
    KOKKOS_FORCEINLINE_FUNCTION std::size_t size() const {return size_;}
    KOKKOS_FORCEINLINE_FUNCTION bool isAllocated() const {return size()!=0;}
    template<class... Indices>
    KOKKOS_FORCEINLINE_FUNCTION Base& operator()(int pid,Indices... indices) const {
      static_assert(sizeof...(Indices)==field_rank,"Wrong number of segment component indices");
      const auto index=std::size_t(pid);
      std::size_t offset;
      if constexpr(Cabana){
        offset=(index/Access::vector_length)*Access::soa_stride+index%Access::vector_length;
        offset+=component_offset(std::index_sequence_for<Indices...>{},indices...);
      }else{
        if constexpr(left)offset=index;
        else offset=index*this->strides_[0];
        if constexpr(field_rank>0){
          int dimension=left?0:1;
          ((offset+=std::size_t(indices)*this->strides_[dimension++]),...);
        }
      }
      return data_[offset];
    }
  };

  template<class Field> struct IsParticleSegment : std::false_type {};
  template<class Type,class Device,class Memory,int VectorLength,int Stride>
  struct IsParticleSegment<Segment<Type,Device,Memory,VectorLength,Stride>> : std::true_type {};
  template<class Type,class Access,bool Cabana>
  struct IsParticleSegment<NativeSegment<Type,Access,Cabana>> : std::true_type {};
#ifndef PP_ENABLE_CAB
  //Dummy slice for when pumi-pic is build without Cabana
  //This is a hack that will go away in PSv2.0
  template <typename T>
  struct DummySlice {
    PP_INLINE T& access(int, int) const {return *x;}
    PP_INLINE T& access(int, int, int) const {return *x;}
    PP_INLINE T& access(int, int, int, int) const {return *x;}
    PP_INLINE T& access(int, int, int, int, int) const {return *x;}
    PP_INLINE std::size_t size() const {return 0;}
    T* x;
  };
#endif

  //Forware declare subsegment
  template <typename Type, typename Device, typename MemoryAccessType=void,
            int VectorLength=1, int Stride=1>
  class SubSegment;


  template <typename Type, typename Device, typename MemoryAccessType=void,
            int VectorLength=1, int Stride=1>
  class Segment {
  public:
    using Base=typename BaseType<Type>::type;

    using ViewType = View<Type*, Device>;
    using memory_space = typename Device::memory_space;
#ifdef PP_ENABLE_CAB
    using SliceType = Cabana::Slice<Type, memory_space, MemoryAccessType,
                                    VectorLength, Stride>;
#else
    using SliceType = DummySlice<Base>;
#endif
    Segment() : is_view(false) {}
    Segment(ViewType v) : is_view(true), view(v) {}
    Segment(SliceType s) : is_view(false), slice(s) {}
    PP_INLINE bool isAllocated() const { return size()!=0; }
    PP_INLINE std::size_t size() const { return is_view?view.extent(0):slice.size(); }
    bool belongs_to(const void* owner) const {return owner_==owner;}
    template<bool Cabana>
    auto native_segment() const {
      PS_ALWAYS_ASSERT(!isAllocated() || is_view!=Cabana);
      if constexpr(Cabana)return NativeSegment<Type,SliceType,true>(slice,owner_);
      else return NativeSegment<Type,ViewType,false>(view,owner_);
    }
    template <typename U, std::size_t N>
    using checkRank = typename std::enable_if<std::rank<Type>::value == N &&
                                              std::is_same<Type, U>::value,
                                              Base>::type;

    template <typename U = Type>
    PP_INLINE checkRank<U, 0>& operator()(const int& particle_index) const {
      if (is_view)
        return view(particle_index);
      else
        return slice.access(particle_index/VectorLength, particle_index%VectorLength);
    }
    template <typename U = Type>
    PP_INLINE checkRank<U, 1>& operator()(const int& particle_index,
                                          const int& i) const {
      if (is_view)
        return view(particle_index, i);
      else
        return slice.access(particle_index/VectorLength, particle_index%VectorLength,
                            i);
    }
    template <typename U = Type>
    PP_INLINE checkRank<U, 2>& operator()(const int& particle_index,
                                          const int& i, const int& j) const {
      if (is_view)
        return view(particle_index, i, j);
      else
        return slice.access(particle_index/VectorLength, particle_index%VectorLength,
                            i, j);
    }
    template <typename U = Type>
    PP_INLINE checkRank<U, 3>& operator()(const int& particle_index,
                                          const int& i, const int& j,
                                          const int& k) const {
      if (is_view)
        return view(particle_index, i, j, k);
      else
        return slice.access(particle_index/VectorLength, particle_index%VectorLength,
                            i, j, k);
    }


    PP_INLINE SubSegment<Type, Device, MemoryAccessType, VectorLength, Stride>
    getComponents(const int& particle_index) const {
      return SubSegment<Type, Device, MemoryAccessType,
                        VectorLength, Stride>(is_view,view, slice,particle_index);
    }

  private:
    template<class,class> friend class ParticleStructure;
    template<class,class> friend class DPS;
    template<class,class> friend class CabM;
    Segment(ViewType value,const void* owner):is_view(true),view(value),owner_(owner){}
    Segment(SliceType value,const void* owner):is_view(false),slice(value),owner_(owner){}
    bool is_view;
    ViewType view;
    SliceType slice;
    const void* owner_=nullptr;
  };


  template <typename Type, typename Device, typename MemoryAccessType,
            int VectorLength, int Stride>
  class SubSegment {
  public:
    using ViewType=View<Type*, Device>;
    using Base=typename BaseType<Type>::type;
    using memory_space = typename Device::memory_space;
#ifdef PP_ENABLE_CAB
    using SliceType = Cabana::Slice<Type, memory_space, MemoryAccessType,
                                    VectorLength, Stride>;
#else
    using SliceType = DummySlice<Base>;
#endif

    PP_INLINE SubSegment(bool is_v, const ViewType& view,
                         const SliceType& slice, const int& particle_index)
      : is_view(is_v), view_(view), slice_(slice), p(particle_index) {}
    PP_INLINE SubSegment(const SubSegment<Type, Device, MemoryAccessType,
                                          VectorLength, Stride>& old)
      : is_view(old.is_view), view_(old.view_), slice_(old.slice_),p(old.p) {}

    template <typename U, std::size_t N>
    using checkRank = typename std::enable_if<std::rank<Type>::value == N &&
                                              std::is_same<Type, U>::value,
                                              Base>::type;

    //Bracket operator for a 1D array
    template <class U = Type>
    PP_INLINE checkRank<U, 1>& operator[](const int& i) const {
      if (is_view)
        return view_(p, i);
      else
        return slice_.access(p / VectorLength, p % VectorLength, i);
    }

    //Parenthesis operator for single value
    template <class U = Type>
    PP_INLINE checkRank<U, 0>& operator()() const {
      if (is_view)
        return view_(p);
      else
        return slice_.access(p / VectorLength, p % VectorLength);
    }

    //Parenthesis operator for 1-dimentional arrays
    template <class U = Type>
    PP_INLINE checkRank<U, 1>& operator()(const int& i) const {
      if (is_view)
        return view_(p, i);
      else
        return slice_.access(p / VectorLength, p % VectorLength, i);
    }

    //Parenthesis operator for 2-dimentional arrays
    template <class U = Type>
    PP_INLINE checkRank<U, 2>& operator()(const int& i, const int& j) const {
      if (is_view)
        return view_(p, i,j);
      else
        return slice_.access(p / VectorLength, p % VectorLength, i, j);
    }

    //Parenthesis operator for 3-dimentional arrays
    template <class U = Type>
    PP_INLINE checkRank<U,3>& operator()(const int& i, const int& j,
                                         const int& k) const {
      if (is_view)
        return view_(p, i,j,k);
      else
        return slice_.access(p / VectorLength, p % VectorLength, i, j, k);
    }
  private:
    bool is_view;
    const ViewType& view_;
    const SliceType& slice_;
    const int p;

  };

}
