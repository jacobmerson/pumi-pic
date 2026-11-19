# Accept failure only at the ownership assertion, not an unrelated signal or
# geometry failure. No search expectation is changed to accommodate bad inputs.
execute_process(COMMAND "${SEARCH_PROBE}" "${SEARCH_DIM}" "${SEARCH_BACKEND}" "${SEARCH_FAILURE}"
  RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 60)
if("${result}" STREQUAL "0" OR NOT "${output}${error}" MATCHES "particle_field_is_owned failed")
  message(FATAL_ERROR "${SEARCH_FAILURE}: expected ownership rejection, got ${result}\n${output}${error}")
endif()
