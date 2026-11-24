#include <ppAssert.h>
#include <string>

int main(int argc,char** argv) {
  Kokkos::ScopeGuard guard(argc,argv);
  if (argc!=2) return 2;
  const std::string mode=argv[1];
  const bool expected=mode.find("fail")==std::string::npos;
  const bool formatted=mode.find("printf")!=std::string::npos;
  if (mode.find("device")==0) {
    Kokkos::parallel_for("assertion_probe",1,KOKKOS_LAMBDA(int) {
      if (formatted) PS_ALWAYS_ASSERT_PRINTF(expected,"assertion probe");
      else PS_ALWAYS_ASSERT(expected);
    });
    Kokkos::fence();
  } else if (mode.find("host")==0) {
    if (formatted) PS_ALWAYS_ASSERT_PRINTF(expected,"assertion probe");
    else PS_ALWAYS_ASSERT(expected);
  } else return 2;
  return 0;
}
