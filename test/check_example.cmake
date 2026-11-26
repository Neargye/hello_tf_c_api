# Runs an example and checks its exit code and output.
# CTest's PASS_REGULAR_EXPRESSION alone would ignore the exit code.
#
# Usage: cmake -Dexample=<executable> -Dexpected_output=<regex> -P check_example.cmake

execute_process(
    COMMAND "${example}"
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE output
    ECHO_OUTPUT_VARIABLE
    ECHO_ERROR_VARIABLE
)

if(NOT result STREQUAL "0")
    message(FATAL_ERROR "Expected ${example} to exit with 0, got: ${result}")
endif()
if(NOT output MATCHES "${expected_output}")
    message(FATAL_ERROR "Expected ${example} output to match: ${expected_output}")
endif()
