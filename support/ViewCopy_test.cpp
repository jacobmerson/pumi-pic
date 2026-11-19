#include <ppView.h>
#include <Kokkos_Core.hpp>
#include <mpi.h>
#include <cstdio>

// Non-square tensor, different source/destination slots, and distinct sentinels
// catch reversed copies as well as changes to unrelated entries or the source.
int copy_tensor() {
  using Tensor=double[2][3];
  using Device=Kokkos::DefaultExecutionSpace::device_type;
  pumipic::View<Tensor*,Device> source("tensor_source",3);
  pumipic::View<Tensor*,Device> destination("tensor_destination",4);
  Kokkos::parallel_for("initialize_tensor_source",3,KOKKOS_LAMBDA(int slot){
    for(int i=0;i<2;++i)for(int j=0;j<3;++j)
      source(slot,i,j)=100*slot+10*i+j+1;
  });
  Kokkos::parallel_for("initialize_tensor_destination",4,KOKKOS_LAMBDA(int slot){
    for(int i=0;i<2;++i)for(int j=0;j<3;++j)
      destination(slot,i,j)=-1000-100*slot-10*i-j;
  });
  Kokkos::parallel_for("copy_tensor_entry",1,KOKKOS_LAMBDA(int){
    pumipic::CopyViewToView<Tensor,Device>(destination,1,source,2);
  });
  const auto src=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),source.view());
  const auto dst=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),destination.view());
  int failures=0;
  for(int slot=0;slot<3;++slot)for(int i=0;i<2;++i)for(int j=0;j<3;++j){
    const double expected=100*slot+10*i+j+1;
    if(src(slot,i,j)!=expected){
      std::fprintf(stderr,"Tensor source changed at (%d,%d,%d): %.0f != %.0f\n",
          slot,i,j,src(slot,i,j),expected);
      ++failures;
    }
  }
  for(int slot=0;slot<4;++slot)for(int i=0;i<2;++i)for(int j=0;j<3;++j){
    const double expected=slot==1?200+10*i+j+1:-1000-100*slot-10*i-j;
    if(dst(slot,i,j)!=expected){
      std::fprintf(stderr,"Tensor destination incorrect at (%d,%d,%d): %.0f != %.0f\n",
          slot,i,j,dst(slot,i,j),expected);
      ++failures;
    }
  }
  return failures;
}

int main(int argc,char** argv) {
  MPI_Init(&argc,&argv);
  Kokkos::initialize(argc,argv);
  const int failures=copy_tensor();
  Kokkos::finalize();
  MPI_Finalize();
  return failures?1:0;
}
