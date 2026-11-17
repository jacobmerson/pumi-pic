#ifndef PSASSERT_H_
#define PSASSERT_H_

#include <Kokkos_Core.hpp>
#include <cstdio>

// borrowed from:
// https://github.com/SCOREC/core/blob/2472c570dc3a9e5acc23146288822733759558a1/pcu/pcu_util.[h|c]

#define PS_ALWAYS_ASSERT(cond)                                  \
  do {                                                         \
    if (!(cond)) {                                             \
      KOKKOS_IF_ON_HOST((                                      \
        char omsg[2048];                                       \
        std::snprintf(omsg, sizeof(omsg),                       \
            "%s failed at %s + %d \n", #cond, __FILE__, __LINE__); \
        pumipic::Assert_Fail(omsg);                             \
      ))                                                      \
      KOKKOS_IF_ON_DEVICE((                                    \
        printf("%s failed at %s + %d\n", #cond, __FILE__, __LINE__); \
        Kokkos::abort("PS_ALWAYS_ASSERT failed");              \
      ))                                                      \
    }                                                         \
  } while (0)

#define PS_ALWAYS_ASSERT_PRINTF(cond, format, ...)              \
  do {                                                         \
    if (!(cond)) {                                             \
      printf(format, ##__VA_ARGS__);                           \
      printf("\n");                                          \
      PS_ALWAYS_ASSERT(false);                                \
    }                                                         \
  } while (0)

namespace pumipic {

void Assert_Fail(const char* msg);

}

#endif
