set(TEST_SOURCES
  ../particle_structs/test/Distribute.cpp
)

function(make_test exename srcname)
  add_executable(${exename} ${srcname} ${TEST_SOURCES})
  target_link_libraries(${exename} pumipic Omega_h::omega_h)
endfunction(make_test)

make_test(ps_combo160 ps_combo160.cpp)
make_test(ps_combo264 ps_combo264.cpp)
add_executable(search_benchmark search.cpp)
target_link_libraries(search_benchmark pumipic Omega_h::omega_h)
add_executable(search_contract search_contract.cpp)
target_link_libraries(search_contract pumipic Omega_h::omega_h)
mpi_test(search_contract_legacy_2d 1 ./search_contract 2 legacy --verify)
mpi_test(search_contract_legacy_3d 1 ./search_contract 3 legacy --verify)
mpi_test(search_contract_legacy_overload 1 ./search_contract 3 overload --verify)
set_tests_properties(search_contract_legacy_2d search_contract_legacy_3d
  search_contract_legacy_overload PROPERTIES LABELS "search" TIMEOUT 120)

# The former BCC counterexample must succeed with output recording both on and off.
mpi_test(search_nonconvex_segment 1 ./search_benchmark 2 1 1 segment nonconvex)
mpi_test(search_nonconvex_no_output 1 ./search_benchmark 2 1 1 no-output nonconvex)
set_tests_properties(search_nonconvex_segment search_nonconvex_no_output
  PROPERTIES LABELS "search" TIMEOUT 120)

set(search_contract_backends csr scs)
if(ENABLE_CABANA)
  list(APPEND search_contract_backends dps)
endif()
foreach(backend IN LISTS search_contract_backends)
  foreach(dim 2 3)
    foreach(api general legacy)
      mpi_test(search_members_contract_${dim}d_${backend}_${api} 1 ./search_contract ${dim} ${api} --verify ${backend})
      set_tests_properties(search_members_contract_${dim}d_${backend}_${api}
        PROPERTIES LABELS "search;storage" TIMEOUT 180)
    endforeach()
  endforeach()
  mpi_test(search_members_contract_3d_${backend}_overload 1 ./search_contract 3 overload --verify ${backend})
  set_tests_properties(search_members_contract_3d_${backend}_overload
    PROPERTIES LABELS "search;storage" TIMEOUT 180)
endforeach()

bob_end_subdir()
