if(NOT runtime_dirs)
    set(runtime_dirs "${library_dir}")
endif()
list(REMOVE_DUPLICATES runtime_dirs)
foreach(dir IN LISTS runtime_dirs)
    file(MAKE_DIRECTORY "${dir}")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${runtime_libraries} "${dir}"
        COMMAND_ERROR_IS_FATAL ANY
    )
endforeach()
