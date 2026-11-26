configure_file("${PROJECT_SOURCE_DIR}/models/graph.pb" graph.pb COPYONLY)

file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/empty_graph.pb" CONTENT "")

add_executable(base.t test.cpp)
target_include_directories(base.t PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/doctest"
)
target_include_scope_guard(base.t)
target_compile_definitions(base.t PRIVATE
    DOCTEST_CONFIG_USE_STD_HEADERS
    HELLO_TF_EXPECTED_VERSION="${TENSORFLOW_VERSION}"
)
add_test(NAME base.t COMMAND base.t)
target_link_libraries(base.t PRIVATE hello_tf_utils)
target_stage_tensorflow_runtime(base.t)

# Expected last lines for the bundled model. Patterns leave trailing digits free for floating-point differences.
set(bundled_model_output [[Output values: -0\.409[0-9]*, -0\.302[0-9]*, 0\.015[0-9]*, 0\.690[0-9]*]])
set(session_run_output "${bundled_model_output}")
set(interface_output "${bundled_model_output}")
set(batch_interface_output [[Output values 2: -0\.413[0-9]*, -0\.305[0-9]*, 0\.019[0-9]*, 0\.685[0-9]*]])
set(repeated_inference_output [[Last output values: 0\.594[0-9]*, 1\.49[0-9]*, 0\.864[0-9]*, -0\.344[0-9]*]])

# add_tf_example and add_tf_utils_example record every example that is built.
get_property(examples GLOBAL PROPERTY HELLO_TF_EXAMPLES)
foreach(example IN LISTS examples)
    if(DEFINED ${example}_output)
        # The script checks both the exit code and the output.
        add_test(NAME ${example}.t
            COMMAND "${CMAKE_COMMAND}"
                "-Dexample=$<TARGET_FILE:${example}>"
                "-Dexpected_output=${${example}_output}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/check_example.cmake"
        )
    else()
        add_test(NAME ${example}.t COMMAND ${example})
    endif()
endforeach()

get_property(hello_tf_tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${hello_tf_tests} PROPERTIES TIMEOUT 120)
