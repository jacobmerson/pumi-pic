# Run failing assertions as child processes, so signals/device traps count as
# successful negative checks only when the expected assertion was reported.
foreach(mode host-pass device-pass host-fail device-fail host-printf-fail device-printf-fail)
  execute_process(COMMAND "${ASSERT_PROBE}" "${mode}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 30)
  if(mode MATCHES "fail")
    if("${result}" STREQUAL "0" OR NOT "${output}${error}" MATCHES "failed at|PS_ALWAYS_ASSERT failed")
      message(FATAL_ERROR "${mode}: assertion did not fail as expected: ${result}\n${output}${error}")
    endif()
  elseif(NOT "${result}" STREQUAL "0")
    message(FATAL_ERROR "${mode}: passing assertion failed: ${result}\n${output}${error}")
  endif()
endforeach()
