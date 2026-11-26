cmake_minimum_required(VERSION 3.20)

project(hello_tf LANGUAGES CXX)

set(TENSORFLOW_VERSION "2.21.0" CACHE STRING "TensorFlow Python wheel version.")
set(HELLO_TF_DEFAULT_TENSORFLOW_ROOT "${CMAKE_BINARY_DIR}/_deps/tensorflow")
set(TENSORFLOW_ROOT "${HELLO_TF_DEFAULT_TENSORFLOW_ROOT}" CACHE PATH "Local TensorFlow wheel extraction directory.")
set(TENSORFLOW_PIP_TARGET "${TENSORFLOW_ROOT}/python")
set(TENSORFLOW_PACKAGE_DIR "${TENSORFLOW_PIP_TARGET}/tensorflow")
option(HELLO_TF_FETCH_TENSORFLOW "Download the TensorFlow Python wheel into TENSORFLOW_ROOT when it is missing." ON)
option(HELLO_TF_BUILD_EXAMPLES "Build TensorFlow C API example executables." ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W4 /WX /permissive-)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -pedantic-errors -Werror)
endif()
add_compile_definitions(SCOPE_GUARD_NO_THROW_ACTION)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

get_filename_component(HELLO_TF_DEFAULT_TENSORFLOW_ROOT_ABS "${HELLO_TF_DEFAULT_TENSORFLOW_ROOT}" ABSOLUTE)
get_filename_component(TENSORFLOW_ROOT_ABS "${TENSORFLOW_ROOT}" ABSOLUTE)
set(HELLO_TF_TENSORFLOW_ROOT_IS_BUILD_CACHE OFF)
if(TENSORFLOW_ROOT_ABS STREQUAL HELLO_TF_DEFAULT_TENSORFLOW_ROOT_ABS)
    set(HELLO_TF_TENSORFLOW_ROOT_IS_BUILD_CACHE ON)
endif()

set(TENSORFLOW_INCLUDE_DIR "${TENSORFLOW_PACKAGE_DIR}/include")
set(TENSORFLOW_C_API_HEADER "${TENSORFLOW_INCLUDE_DIR}/tensorflow/c/c_api.h")
# Wheels are built per Python version; on Windows they link pythonXY.dll.
set(TENSORFLOW_VERSION_STAMP "${TENSORFLOW_PIP_TARGET}/.tensorflow-${TENSORFLOW_VERSION}-cp${Python3_VERSION_MAJOR}${Python3_VERSION_MINOR}")

function(hello_tf_fetch_tensorflow_wheel)
    if(NOT HELLO_TF_FETCH_TENSORFLOW)
        message(FATAL_ERROR "TensorFlow ${TENSORFLOW_VERSION} for Python ${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR} not found at ${TENSORFLOW_PIP_TARGET}. Configure with -DHELLO_TF_FETCH_TENSORFLOW=ON or provide -DTENSORFLOW_ROOT=<path>.")
    endif()

    if(NOT HELLO_TF_TENSORFLOW_ROOT_IS_BUILD_CACHE)
        message(FATAL_ERROR "Refusing to overwrite external TENSORFLOW_ROOT=${TENSORFLOW_ROOT}. Provide a valid TensorFlow extraction or use the default build-local TENSORFLOW_ROOT for auto-fetch.")
    endif()

    # Download next to the cache and replace the cache only after the download succeeds.
    set(download_dir "${TENSORFLOW_ROOT}/python-download")
    file(REMOVE_RECURSE "${download_dir}")
    file(MAKE_DIRECTORY "${download_dir}")

    execute_process(
        COMMAND
            "${Python3_EXECUTABLE}" -m pip install
            --disable-pip-version-check
            --no-cache-dir
            --only-binary=:all:
            --no-deps
            --target "${download_dir}"
            "tensorflow==${TENSORFLOW_VERSION}"
        RESULT_VARIABLE tensorflow_fetch_result
    )
    if(NOT tensorflow_fetch_result EQUAL 0)
        file(REMOVE_RECURSE "${download_dir}")
        message(FATAL_ERROR "Failed to fetch the TensorFlow ${TENSORFLOW_VERSION} wheel for Python ${Python3_VERSION} (${Python3_EXECUTABLE}); see the pip output above. "
            "If pip found no matching distribution, configure with -DPython3_EXECUTABLE=<python> for a Python version that TensorFlow ${TENSORFLOW_VERSION} publishes wheels for.")
    endif()

    if(NOT EXISTS "${download_dir}/tensorflow/include/tensorflow/c/c_api.h")
        file(REMOVE_RECURSE "${download_dir}")
        message(FATAL_ERROR "TensorFlow ${TENSORFLOW_VERSION} wheel fetched, but its C API header is missing")
    endif()

    file(REMOVE_RECURSE "${TENSORFLOW_PIP_TARGET}")
    file(RENAME "${download_dir}" "${TENSORFLOW_PIP_TARGET}")
    file(WRITE "${TENSORFLOW_VERSION_STAMP}" "${TENSORFLOW_VERSION}\n")
endfunction()

set(HELLO_TF_TENSORFLOW_CACHE_NEEDS_FETCH OFF)
if(NOT EXISTS "${TENSORFLOW_VERSION_STAMP}")
    if(EXISTS "${TENSORFLOW_C_API_HEADER}" AND NOT HELLO_TF_TENSORFLOW_ROOT_IS_BUILD_CACHE)
        message(STATUS "Using TensorFlow from external TENSORFLOW_ROOT without version stamp: ${TENSORFLOW_ROOT}")
    else()
        set(HELLO_TF_TENSORFLOW_CACHE_NEEDS_FETCH ON)
    endif()
elseif(NOT EXISTS "${TENSORFLOW_C_API_HEADER}")
    if(HELLO_TF_TENSORFLOW_ROOT_IS_BUILD_CACHE AND HELLO_TF_FETCH_TENSORFLOW)
        message(STATUS "TensorFlow cache stamp exists, but C API header is missing; refreshing build-local cache")
        set(HELLO_TF_TENSORFLOW_CACHE_NEEDS_FETCH ON)
    else()
        message(FATAL_ERROR "TensorFlow cache stamp exists, but C API header was not found in ${TENSORFLOW_INCLUDE_DIR}")
    endif()
endif()

if(HELLO_TF_TENSORFLOW_CACHE_NEEDS_FETCH)
    hello_tf_fetch_tensorflow_wheel()
endif()

if(NOT EXISTS "${TENSORFLOW_C_API_HEADER}")
    message(FATAL_ERROR "TensorFlow C API header not found in ${TENSORFLOW_INCLUDE_DIR}")
endif()

set(TENSORFLOW_LIBRARY_DIRS
    "${TENSORFLOW_PACKAGE_DIR}"
    "${TENSORFLOW_PACKAGE_DIR}/python"
)

function(hello_tf_find_tensorflow_libraries)
    unset(TENSORFLOW_LIBRARY)
    unset(TENSORFLOW_LIBRARY CACHE)
    unset(TENSORFLOW_FRAMEWORK_LIBRARY)
    unset(TENSORFLOW_FRAMEWORK_LIBRARY CACHE)
    unset(TENSORFLOW_RUNTIME_LIBRARY)
    unset(TENSORFLOW_RUNTIME_LIBRARY CACHE)
    unset(TENSORFLOW_FRAMEWORK_RUNTIME_LIBRARY)
    unset(TENSORFLOW_FRAMEWORK_RUNTIME_LIBRARY CACHE)

    if(WIN32)
        find_library(TENSORFLOW_LIBRARY
            NAMES tensorflow _pywrap_tensorflow_common tensorflow_cc
            PATHS ${TENSORFLOW_LIBRARY_DIRS}
            NO_DEFAULT_PATH
        )
        if(NOT TENSORFLOW_LIBRARY)
            find_file(TENSORFLOW_LIBRARY
                NAMES tensorflow.lib _pywrap_tensorflow_common.dll.if.lib tensorflow_cc.lib tensorflow_cc.2.dll.if.lib
                PATHS ${TENSORFLOW_LIBRARY_DIRS}
                NO_DEFAULT_PATH
            )
        endif()
        find_file(TENSORFLOW_FRAMEWORK_LIBRARY
            NAMES tensorflow_framework.lib tensorflow_framework.2.dll.if.lib
            PATHS ${TENSORFLOW_LIBRARY_DIRS}
            NO_DEFAULT_PATH
        )
        find_file(TENSORFLOW_RUNTIME_LIBRARY
            NAMES tensorflow.dll _pywrap_tensorflow_common.dll tensorflow_cc.dll tensorflow_cc.2.dll
            PATHS ${TENSORFLOW_LIBRARY_DIRS}
            NO_DEFAULT_PATH
        )
        find_file(TENSORFLOW_FRAMEWORK_RUNTIME_LIBRARY
            NAMES tensorflow_framework.dll tensorflow_framework.2.dll
            PATHS ${TENSORFLOW_LIBRARY_DIRS}
            NO_DEFAULT_PATH
        )
    elseif(APPLE)
        find_library(TENSORFLOW_LIBRARY
            NAMES tensorflow libtensorflow.dylib tensorflow_cc libtensorflow_cc.2.dylib
            PATHS ${TENSORFLOW_LIBRARY_DIRS}
            NO_DEFAULT_PATH
        )
        if(NOT TENSORFLOW_LIBRARY)
            find_file(TENSORFLOW_LIBRARY
                NAMES libtensorflow.dylib _pywrap_tensorflow_common.so _pywrap_tensorflow_internal.so libtensorflow_cc.2.dylib
                PATHS ${TENSORFLOW_LIBRARY_DIRS}
                NO_DEFAULT_PATH
            )
        endif()
        find_file(TENSORFLOW_FRAMEWORK_LIBRARY
            NAMES libtensorflow_framework.2.dylib libtensorflow_framework.dylib
            PATHS ${TENSORFLOW_LIBRARY_DIRS}
            NO_DEFAULT_PATH
        )
    else()
        find_library(TENSORFLOW_LIBRARY
            NAMES tensorflow libtensorflow.so tensorflow_cc libtensorflow_cc.so.2
            PATHS ${TENSORFLOW_LIBRARY_DIRS}
            NO_DEFAULT_PATH
        )
        if(NOT TENSORFLOW_LIBRARY)
            find_file(TENSORFLOW_LIBRARY
                NAMES libtensorflow.so _pywrap_tensorflow_common.so _pywrap_tensorflow_internal.so libtensorflow_cc.so.2
                PATHS ${TENSORFLOW_LIBRARY_DIRS}
                NO_DEFAULT_PATH
            )
        endif()
        find_file(TENSORFLOW_FRAMEWORK_LIBRARY
            NAMES libtensorflow_framework.so.2 libtensorflow_framework.so
            PATHS ${TENSORFLOW_LIBRARY_DIRS}
            NO_DEFAULT_PATH
        )
    endif()

    # Name the first missing library, or leave it empty when everything was found.
    set(missing "")
    if(NOT TENSORFLOW_LIBRARY)
        set(missing "TensorFlow native library")
    elseif(WIN32 AND NOT TENSORFLOW_RUNTIME_LIBRARY)
        set(missing "TensorFlow runtime DLL")
    elseif(WIN32 AND TENSORFLOW_FRAMEWORK_LIBRARY AND NOT TENSORFLOW_FRAMEWORK_RUNTIME_LIBRARY)
        set(missing "TensorFlow framework runtime DLL")
    endif()

    set(TENSORFLOW_LIBRARY "${TENSORFLOW_LIBRARY}" PARENT_SCOPE)
    set(TENSORFLOW_FRAMEWORK_LIBRARY "${TENSORFLOW_FRAMEWORK_LIBRARY}" PARENT_SCOPE)
    set(TENSORFLOW_RUNTIME_LIBRARY "${TENSORFLOW_RUNTIME_LIBRARY}" PARENT_SCOPE)
    set(TENSORFLOW_FRAMEWORK_RUNTIME_LIBRARY "${TENSORFLOW_FRAMEWORK_RUNTIME_LIBRARY}" PARENT_SCOPE)
    set(TENSORFLOW_MISSING_LIBRARY "${missing}" PARENT_SCOPE)
endfunction()

hello_tf_find_tensorflow_libraries()
if(TENSORFLOW_MISSING_LIBRARY AND HELLO_TF_TENSORFLOW_ROOT_IS_BUILD_CACHE AND HELLO_TF_FETCH_TENSORFLOW)
    message(STATUS "TensorFlow cache is missing native libraries; refreshing build-local cache")
    hello_tf_fetch_tensorflow_wheel()
    hello_tf_find_tensorflow_libraries()
endif()
if(TENSORFLOW_MISSING_LIBRARY)
    message(FATAL_ERROR "${TENSORFLOW_MISSING_LIBRARY} not found in ${TENSORFLOW_LIBRARY_DIRS}")
endif()

message(STATUS "TensorFlow include dir: ${TENSORFLOW_INCLUDE_DIR}")
message(STATUS "TensorFlow link libraries: ${TENSORFLOW_LIBRARY} ${TENSORFLOW_FRAMEWORK_LIBRARY}")

get_filename_component(TENSORFLOW_LIBRARY_DIR "${TENSORFLOW_LIBRARY}" DIRECTORY)
set(CMAKE_BUILD_RPATH "${TENSORFLOW_LIBRARY_DIR}")

add_library(tensorflow SHARED IMPORTED GLOBAL)
set_target_properties(tensorflow PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${TENSORFLOW_INCLUDE_DIR}"
)
if(TENSORFLOW_FRAMEWORK_LIBRARY)
    set_property(TARGET tensorflow APPEND PROPERTY INTERFACE_LINK_LIBRARIES "${TENSORFLOW_FRAMEWORK_LIBRARY}")
endif()

if(WIN32)
    set_target_properties(tensorflow PROPERTIES
        IMPORTED_IMPLIB "${TENSORFLOW_LIBRARY}"
        IMPORTED_LOCATION "${TENSORFLOW_RUNTIME_LIBRARY}"
    )
    set(TENSORFLOW_RUNTIME_LIBRARIES "${TENSORFLOW_RUNTIME_LIBRARY}")
    if(TENSORFLOW_FRAMEWORK_RUNTIME_LIBRARY)
        list(APPEND TENSORFLOW_RUNTIME_LIBRARIES "${TENSORFLOW_FRAMEWORK_RUNTIME_LIBRARY}")
    endif()

    # A venv keeps python.exe in Scripts and the runtime DLL in its base installation.
    get_filename_component(python_executable_dir "${Python3_EXECUTABLE}" DIRECTORY)
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" -c "import sys; print(sys.base_prefix)"
        OUTPUT_VARIABLE python_base_dir OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
    file(TO_CMAKE_PATH "${python_base_dir}" python_base_dir)
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            "-Druntime_libraries=${TENSORFLOW_RUNTIME_LIBRARIES}"
            "-Dpython_dirs=${python_executable_dir};${python_base_dir}"
            "-DCMAKE_OBJDUMP=${CMAKE_OBJDUMP}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/find_tensorflow_python_runtime.cmake"
        OUTPUT_VARIABLE python_runtime_dlls OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
    list(APPEND TENSORFLOW_RUNTIME_LIBRARIES ${python_runtime_dlls})

    add_custom_target(tensorflow_runtime
        COMMAND "${CMAKE_COMMAND}"
            "-Druntime_dirs=$<TARGET_GENEX_EVAL:tensorflow_runtime,$<TARGET_PROPERTY:tensorflow_runtime,HELLO_TF_RUNTIME_DIRS>>"
            "-Druntime_libraries=${TENSORFLOW_RUNTIME_LIBRARIES}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/copy_tensorflow_runtime.cmake"
        VERBATIM
    )
else()
    set_target_properties(tensorflow PROPERTIES IMPORTED_LOCATION "${TENSORFLOW_LIBRARY}")
endif()

function(target_stage_tensorflow_runtime target)
    if(WIN32)
        set_property(TARGET tensorflow_runtime APPEND PROPERTY HELLO_TF_RUNTIME_DIRS "$<TARGET_FILE_DIR:${target}>")
        add_dependencies(${target} tensorflow_runtime)
    endif()
endfunction()

function(target_link_tensorflow target)
    target_link_libraries(${target} PRIVATE tensorflow)
    target_stage_tensorflow_runtime(${target})
endfunction()

function(target_include_scope_guard target)
    target_include_directories(${target} PRIVATE
        "${PROJECT_SOURCE_DIR}/src/3rdparty/scope_guard/include"
    )
endfunction()

# Examples added by these functions are registered as tests in test/CMakeLists.txt.
function(add_tf_example target)
    add_executable(${target} ${ARGN})
    target_include_scope_guard(${target})
    target_link_tensorflow(${target})
    set_property(GLOBAL APPEND PROPERTY HELLO_TF_EXAMPLES ${target})
endfunction()

add_library(hello_tf_utils STATIC src/tf_utils.cpp src/tf_utils.hpp)
target_include_directories(hello_tf_utils PUBLIC
    "${PROJECT_SOURCE_DIR}/src"
)
target_compile_features(hello_tf_utils PUBLIC cxx_std_17)
target_include_scope_guard(hello_tf_utils)
target_link_libraries(hello_tf_utils PUBLIC tensorflow)

function(add_tf_utils_example target)
    add_executable(${target} ${ARGN})
    target_include_scope_guard(${target})
    target_link_libraries(${target} PRIVATE hello_tf_utils)
    target_stage_tensorflow_runtime(${target})
    set_property(GLOBAL APPEND PROPERTY HELLO_TF_EXAMPLES ${target})
endfunction()

if(HELLO_TF_BUILD_EXAMPLES)
    add_tf_example(hello_tf src/hello_tf.cpp)
    add_tf_utils_example(session_run src/session_run.cpp)
    add_tf_utils_example(repeated_inference src/repeated_inference.cpp)
    add_tf_example(load_graph src/load_graph.cpp)
    add_tf_utils_example(interface src/interface.cpp)
    add_tf_utils_example(graph_info src/graph_info.cpp)
    add_tf_example(create_tensor src/create_tensor.cpp)
    add_tf_utils_example(create_string_tensor src/create_string_tensor.cpp)
    add_tf_utils_example(image_example src/image_example.cpp)
    add_tf_utils_example(target_operation src/target_operation.cpp)
    add_tf_utils_example(tensor_info src/tensor_info.cpp)
    add_tf_example(allocate_tensor src/allocate_tensor.cpp)
    add_tf_utils_example(batch_interface src/batch_interface.cpp)

    find_package(OpenCV QUIET COMPONENTS core imgcodecs imgproc)
    if(OpenCV_FOUND)
        message(STATUS "OpenCV found: ${OpenCV_VERSION}")
        add_tf_utils_example(opencv_image_file_example src/opencv_image_file_example.cpp)
        target_include_directories(opencv_image_file_example SYSTEM PRIVATE ${OpenCV_INCLUDE_DIRS})
        target_link_libraries(opencv_image_file_example PRIVATE ${OpenCV_LIBS})
        if(WIN32)
            # Copy the OpenCV DLLs next to the example, as for TensorFlow.
            foreach(opencv_library IN LISTS OpenCV_LIBS)
                add_custom_command(TARGET opencv_image_file_example POST_BUILD
                    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                        "$<TARGET_FILE:${opencv_library}>" "$<TARGET_FILE_DIR:opencv_image_file_example>"
                )
            endforeach()
        endif()
    else()
        message(STATUS "OpenCV not found; skipping opencv_image_file_example")
    endif()
endif()

configure_file(models/graph.pb ${CMAKE_CURRENT_BINARY_DIR}/graph.pb COPYONLY)

include(CTest)
if(BUILD_TESTING)
    add_subdirectory(test)
endif()
