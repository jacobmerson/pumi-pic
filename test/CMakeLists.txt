function(make_test exename srcname)
  add_executable(${exename} ${srcname})
  target_link_libraries(${exename} pumipic Omega_h::omega_h)

  if(ENABLE_PCMS)
    target_link_libraries(${exename} pcms::core)
  endif()
endfunction(make_test)

make_test(print_partition print_partition.cpp)
make_test(print_classification print_classification.cpp)
make_test(full_mesh test_full_mesh.cpp)
make_test(test_adj test_adj.cpp)
make_test(ptn_loading test_ptn_loading.cpp)
make_test(file_rw test_file.cpp)
make_test(comm_array test_comm_array.cpp)
make_test(barycentric test_barycentric.cpp)
make_test(linetri_intersection test_linetri_intersection.cpp)
make_test(pseudoPushAndSearch pseudoPushAndSearch.cpp)
make_test(input_construct test_input_construct.cpp)
make_test(test_lb test_lb.cpp)
make_test(moller_trumbore_test moller_trumbore_line_tri_test.cpp)
if(OMEGA_HAS_REVCLASS)
  make_test(test_revClass test_revClass.cpp)
endif()
make_test(search2d search2d.cpp)
make_test(pseudoXGCm pseudoXGCm.cpp)
make_test(pseudoXGCm_scatter pseudoXGCm_scatter.cpp)
make_test(loadSerialMesh loadSerialMesh.cpp)
make_test(particle_adapt particle_adapt.cpp)
make_test(particle_adapt_snap particle_adapt_snap.cpp)
include(testing.cmake)

bob_end_subdir()

# Shared geometric fixtures exercise the public API, including on master.
make_test(geometry_worker geometry/geometry_worker.cpp)
find_package(Python3 3.9 COMPONENTS Interpreter REQUIRED)
set(geometry_backends csr scs)
if(ENABLE_CABANA)
  list(APPEND geometry_backends dps)
endif()
foreach(backend IN LISTS geometry_backends)
  add_test(NAME geometry_corpus_${backend}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/geometry/driver.py
      $<TARGET_FILE:geometry_worker> --backend ${backend}
      --data-dir ${TEST_DATA_DIR}
      --output ${CMAKE_CURRENT_BINARY_DIR}/geometry-${backend}.json)
  set_tests_properties(geometry_corpus_${backend} PROPERTIES
    LABELS "search;geometry;regression" TIMEOUT 900)
endforeach()
make_test(geometry_projection_worker geometry/projection_worker.cpp)
foreach(dim 2 3)
  add_test(NAME geometry_projection_${dim}d
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/geometry/projection.py
      $<TARGET_FILE:geometry_projection_worker> --dim ${dim}
      --output ${CMAKE_CURRENT_BINARY_DIR}/geometry-projection-${dim}d.json)
  set_tests_properties(geometry_projection_${dim}d PROPERTIES
    LABELS "search;geometry;primitive;stress" TIMEOUT 180)
endforeach()
foreach(backend IN LISTS geometry_backends)
  add_test(NAME geometry_fuzz_regressions_${backend}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/geometry/driver.py
      $<TARGET_FILE:geometry_worker> --backend ${backend}
      --corpus ${CMAKE_CURRENT_SOURCE_DIR}/geometry/fuzz_regressions.json
      --output ${CMAKE_CURRENT_BINARY_DIR}/geometry-fuzz-${backend}.json)
  set_tests_properties(geometry_fuzz_regressions_${backend} PROPERTIES
    LABELS "search;geometry;fuzz-regression" TIMEOUT 180)
endforeach()
foreach(backend IN LISTS geometry_backends)
  add_test(NAME geometry_fuad_files_${backend}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/geometry/driver.py
      $<TARGET_FILE:geometry_worker> --backend ${backend}
      --data-dir ${TEST_DATA_DIR}
      --corpus ${CMAKE_CURRENT_SOURCE_DIR}/geometry/file_regressions.json
      --output ${CMAKE_CURRENT_BINARY_DIR}/geometry-files-${backend}.json)
  set_tests_properties(geometry_fuad_files_${backend} PROPERTIES
    LABELS "search;geometry;regression" TIMEOUT 180)
endforeach()
make_test(geometry_fuad_line geometry/fuad_line_edge.cpp)
make_test(geometry_fuad_triangle geometry/fuad_triangle.cpp)
mpi_test(geometry_fuad_line 1 ./geometry_fuad_line ${TEST_DATA_DIR}/square2d4elem.msh)
mpi_test(geometry_fuad_triangle 1 ./geometry_fuad_triangle ${TEST_DATA_DIR}/cube6tet.msh)
set_tests_properties(geometry_fuad_line geometry_fuad_triangle PROPERTIES
  LABELS "search;geometry;primitive" TIMEOUT 180)
add_test(NAME geometry_exact_oracle COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/geometry/test_oracle.py)
set_tests_properties(geometry_exact_oracle PROPERTIES LABELS "search;geometry;oracle")
foreach(backend IN LISTS geometry_backends)
  add_test(NAME geometry_adjacency_placements_${backend}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/geometry/driver.py
      $<TARGET_FILE:geometry_worker> --backend ${backend}
      --corpus ${CMAKE_CURRENT_SOURCE_DIR}/geometry/additional_cases.json
      --output ${CMAKE_CURRENT_BINARY_DIR}/geometry-adjacency-${backend}.json)
  add_test(NAME geometry_no_output_${backend}
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/geometry/driver.py
      $<TARGET_FILE:geometry_worker> --backend ${backend} --no-output
      --data-dir ${TEST_DATA_DIR}
      --output ${CMAKE_CURRENT_BINARY_DIR}/geometry-no-output-${backend}.json)
  set_tests_properties(geometry_adjacency_placements_${backend} geometry_no_output_${backend}
    PROPERTIES LABELS "search;geometry;regression" TIMEOUT 900)
endforeach()
add_custom_target(geometry_validation_binaries DEPENDS geometry_worker
  geometry_projection_worker geometry_fuad_line geometry_fuad_triangle)
