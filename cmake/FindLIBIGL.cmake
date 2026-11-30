# - Try to find the LIBIGL library
# Once done this will define
#
#  LIBIGL_FOUND - system has LIBIGL
#  LIBIGL_INCLUDE_DIR - **the** LIBIGL include directory
if(TARGET igl::igl_core)
    return()
endif()

# Current libigl installs export an imported core target. The old project
# expected libigl's source-tree CMake module, which is no longer installed.
find_package(libigl CONFIG QUIET
    PATHS /usr/lib/cmake/igl /usr/local/lib/cmake/igl)
if(TARGET igl::igl_core)
    get_target_property(LIBIGL_INCLUDE_DIR igl::igl_core INTERFACE_INCLUDE_DIRECTORIES)
    set(LIBIGL_FOUND TRUE)
    return()
endif()

# Keep support for the source-tree layout used by the original project.
find_path(LIBIGL_INCLUDE_DIR igl/readOBJ.h
    HINTS ENV LIBIGL ENV LIBIGLROOT ENV LIBIGL_ROOT ENV LIBIGL_DIR
    PATHS ${CMAKE_SOURCE_DIR}/../libigl ${CMAKE_SOURCE_DIR}/../../libigl
    PATH_SUFFIXES include)
if(LIBIGL_INCLUDE_DIR)
    list(APPEND CMAKE_MODULE_PATH "${LIBIGL_INCLUDE_DIR}/../cmake")
    include(libigl OPTIONAL)
    set(LIBIGL_FOUND TRUE)
else()
    message(FATAL_ERROR "libigl was not found. Install libigl or set LIBIGL_INCLUDE_DIR.")
endif()
