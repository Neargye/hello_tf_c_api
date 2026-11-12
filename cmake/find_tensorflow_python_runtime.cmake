cmake_minimum_required(VERSION 3.20)

# Inspect the wheel DLLs so a standalone TensorFlow build needs no Python DLL.
set(CMAKE_GET_RUNTIME_DEPENDENCIES_PLATFORM windows+pe)
file(GET_RUNTIME_DEPENDENCIES
    LIBRARIES ${runtime_libraries}
    DIRECTORIES ${python_dirs}
    PRE_INCLUDE_REGEXES "^python[0-9]+t?(_d)?[.]dll$"
    PRE_EXCLUDE_REGEXES ".*"
    RESOLVED_DEPENDENCIES_VAR found
    UNRESOLVED_DEPENDENCIES_VAR missing
)
if(missing)
    message(FATAL_ERROR "TensorFlow requires ${missing}. Set Python3_EXECUTABLE to the matching Python installation.")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -E echo "${found}" COMMAND_ERROR_IS_FATAL ANY)
