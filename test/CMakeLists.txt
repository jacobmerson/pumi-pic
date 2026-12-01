function(make_test exename srcname)
  add_executable(${exename} ${srcname})
  target_link_libraries(${exename} pumipic Omega_h::omega_h)

  if(ENABLE_PCMS)
    target_link_libraries(${exename} pcms::core)
  endif()
endfunction(make_test)

make_test(test_trace_particle_through_mesh test_trace_particle_through_mesh.cpp)
make_test(test_ParticleTracer test_ParticleTracer.cpp)
make_test(test_search_mesh test_search_mesh.cpp)
make_test(test_find_exit_face test_find_exit_face.cpp)
make_test(test_find_exit_face_3D test_find_exit_face_3D.cpp)
make_test(test_line_edge_2d test_line_edge_2d.cpp)
make_test(test_triangle_intersections test_triangle_intersections.cpp)
make_test(test_search_mesh_gmsh test_search_mesh_gmsh.cpp)
make_test(test_particle_search test_particle_search.cpp)
make_test(test_segment_near_edge test_segment_near_edge.cpp)
make_test(test_contained_segment test_contained_segment.cpp)
make_test(test_search_boundary_regressions test_search_boundary_regressions.cpp)
make_test(test_trace_execution test_trace_execution.cpp)
make_test(test_search_correctness test_search_correctness.cpp)
make_test(test_search_member_storage test_search_member_storage.cpp)
make_test(test_search_map_certification test_search_map_certification.cpp)
make_test(test_always_assert test_always_assert.cpp)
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

set(search_member_backends csr scs)
if(ENABLE_CABANA)
  list(APPEND search_member_backends dps)
endif()
foreach(backend IN LISTS search_member_backends)
  foreach(dim 2 3)
    mpi_test(search_members_storage_${dim}d_${backend} 1 ./test_search_member_storage ${dim} ${backend})
    mpi_test(search_members_migration_${dim}d_${backend} 2 ./test_search_member_storage ${dim} ${backend})
    mpi_test(search_members_execution_${dim}d_${backend} 1 ./test_trace_execution ${dim} ${backend})
    mpi_test(search_members_oracle_${dim}d_${backend} 1 ./test_search_correctness ${dim} ${backend})
    set_tests_properties(search_members_storage_${dim}d_${backend}
      search_members_migration_${dim}d_${backend}
      search_members_execution_${dim}d_${backend}
      search_members_oracle_${dim}d_${backend}
      PROPERTIES LABELS "search;storage" TIMEOUT 180)
    foreach(failure external-origin external-destination foreign-origin foreign-state)
      set(ownership_test search_ownership_${dim}d_${backend}_${failure})
      add_test(NAME ${ownership_test} COMMAND ${CMAKE_COMMAND}
        -DSEARCH_PROBE=$<TARGET_FILE:test_search_member_storage>
        -DSEARCH_DIM=${dim} -DSEARCH_BACKEND=${backend} -DSEARCH_FAILURE=${failure}
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_particle_field_ownership.cmake)
      set_tests_properties(${ownership_test} PROPERTIES LABELS "search;storage" TIMEOUT 90)
    endforeach()
  endforeach()
endforeach()

bob_end_subdir()

# Shared geometric fixtures exercise the public API, including on master.
make_test(geometry_worker geometry/geometry_worker.cpp)
option(PUMIPIC_BUILD_ENTITY_NATIVE_EXPERIMENT "Build isolated entity-native traversal checks" OFF)
if(PUMIPIC_BUILD_ENTITY_NATIVE_EXPERIMENT)
  if(ENABLE_CABANA)
    make_test(entity_native_benchmark benchmarks/entity_walk.cpp)
    make_test(element_walk_benchmark benchmarks/element_walk.cpp)
  endif()
  foreach(check entity_native_bounds entity_native_precomputed_bounds entity_consistent_bands)
    make_test(${check} ${check}.cpp)
    add_test(NAME ${check} COMMAND ${check})
    set_tests_properties(${check} PROPERTIES
      LABELS "search;entity;geometry" ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
  endforeach()
  make_test(entity_native_precomputed_particles entity_native_particles.cpp)
  target_compile_definitions(entity_native_precomputed_particles PRIVATE PUMIPIC_TEST_PRECOMPUTED=1)
  add_test(NAME entity_native_precomputed_particles COMMAND entity_native_precomputed_particles)
  set_tests_properties(entity_native_precomputed_particles PROPERTIES
    LABELS "search;entity;storage" ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
  make_test(entity_native_particles entity_native_particles.cpp)
  add_test(NAME entity_native_particles COMMAND entity_native_particles)
  set_tests_properties(entity_native_particles PROPERTIES
    ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
  if(NOT Kokkos_ENABLE_CUDA AND NOT Kokkos_ENABLE_HIP)
    make_test(entity_native_precomputed_geometry entity_native.cpp)
    target_compile_definitions(entity_native_precomputed_geometry PRIVATE PUMIPIC_TEST_PRECOMPUTED=1)
    add_test(NAME entity_native_precomputed_geometry COMMAND entity_native_precomputed_geometry)
    set_tests_properties(entity_native_precomputed_geometry PROPERTIES
      LABELS "search;entity;geometry" ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
    make_test(entity_native_geometry entity_native.cpp)
    add_test(NAME entity_native_geometry COMMAND entity_native_geometry)
    set_tests_properties(entity_native_geometry PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
  endif()
endif()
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

# Build the production search and storage review checks in one dependency graph.
add_custom_target(search_review_validation_binaries DEPENDS
  geometry_validation_binaries test_trace_execution test_search_member_storage
  test_search_correctness test_segment_near_edge test_search_boundary_regressions
  test_ParticleTracer test_trace_particle_through_mesh search_contract search_benchmark)
