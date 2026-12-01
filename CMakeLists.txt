cmake_minimum_required(VERSION 3.26.5)
project(ParaS VERSION 26.10.0 LANGUAGES C CXX)

# Set GCC toolchain path for Clang
set(CMAKE_C_COMPILER clang)
set(CMAKE_CXX_COMPILER clang++)

if(NOT CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 20)
endif()

#setting paras version info

if(NOT PARAS_VERSION_MAJOR)
  set(PARAS_VERSION_MAJOR ${PROJECT_VERSION_MAJOR})
endif()

if(NOT PARAS_VERSION_MINOR)
  set(PARAS_VERSION_MINOR ${PROJECT_VERSION_MINOR})
endif()

if(NOT PARAS_VERSION_PATCH)
  set(PARAS_VERSION_PATCH ${PROJECT_VERSION_PATCH})
endif()

if(NOT PARAS_VERSION_SUFFIX)
  set(PARAS_VERSION_SUFFIX "")
endif()

set(PARAS_MAJOR_VERSION ${PARAS_VERSION_MAJOR})
set(PARAS_MINOR_VERSION ${PARAS_VERSION_MINOR})
set(PARAS_PATCH_VERSION ${PARAS_VERSION_PATCH})

if (NOT PARAS_VERSION)
	set(PARAS_VERSION "${PARAS_VERSION_MAJOR}.${PARAS_VERSION_MINOR}.${PARAS_VERSION_PATCH}")
endif()


message(STATUS "Setting up configuration for PARAS v${PARAS_VERSION}")

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

set(PARAS_GCC_TOOLCHAIN "" CACHE PATH "GCC installation passed to clang as --gcc-toolchain (optional)")
set(PARAS_GCC_LIBDIR "")
if(PARAS_GCC_TOOLCHAIN)
	if(EXISTS "${PARAS_GCC_TOOLCHAIN}/lib64")
		set(PARAS_GCC_LIBDIR "${PARAS_GCC_TOOLCHAIN}/lib64")
	else()
		set(PARAS_GCC_LIBDIR "${PARAS_GCC_TOOLCHAIN}/lib")
	endif()
	message(STATUS "GCC toolchain for clang: ${PARAS_GCC_TOOLCHAIN} (libstdc++ from ${PARAS_GCC_LIBDIR})")
	string(APPEND CMAKE_CXX_FLAGS " --gcc-toolchain=${PARAS_GCC_TOOLCHAIN}")
	string(APPEND CMAKE_C_FLAGS " --gcc-toolchain=${PARAS_GCC_TOOLCHAIN}")
	string(APPEND CMAKE_EXE_LINKER_FLAGS " -L${PARAS_GCC_LIBDIR} -Wl,-rpath,${PARAS_GCC_LIBDIR}")
	string(APPEND CMAKE_SHARED_LINKER_FLAGS " -L${PARAS_GCC_LIBDIR} -Wl,-rpath,${PARAS_GCC_LIBDIR}")
endif()

option(PARAS_BUFFERS "Enable sycl::buffer and sycl::accessor for GPU targets (CPU builds always have them; default OFF: GPU code is USM only)" OFF)
if(PARAS_BUFFERS)
	set(PARAS_BUFFERS_DEFAULT 1)
	message(STATUS "sycl::buffer / sycl::accessor: on for CPU and GPU (PARAS_BUFFERS=ON)")
else()
	set(PARAS_BUFFERS_DEFAULT 0)
	message(STATUS "sycl::buffer / sycl::accessor: on for CPU, off for GPU (PARAS_BUFFERS=OFF)")
endif()

#include_directories(${PROJECT_SOURCE_DIR}/include)

if(NOT DEFINED PARAS_INSTALL_PREFIX)
	message(FATAL_ERROR "Install path required. Use -DPARAS_INSTALL_PREFIX to specify")
else()
	cmake_path(ABSOLUTE_PATH PARAS_INSTALL_PREFIX
		BASE_DIRECTORY ${CMAKE_BINARY_DIR}
		OUTPUT_VARIABLE CMAKE_INSTALL_PREFIX)

	message(STATUS "Setting up Paths ... ${CMAKE_INSTALL_PREFIX}")
	if(NOT DEFINED PARAS_BASE_COMPILER)
		message(FATAL_ERROR "ParaS base compiler not specified. Use -DPARAS_BASE_COMPILER to specify")
	else()
		file(WRITE ${CMAKE_INSTALL_PREFIX}/include/pathfinder.hpp
"#ifndef __PARAS_PATHFINDER_HPP__
#define __PARAS_PATHFINDER_HPP__

#define PARAS_INSTALL_PREFIX \"${CMAKE_INSTALL_PREFIX}\"
#define PARAS_BASE_COMPILER \"${PARAS_BASE_COMPILER}\"
#define PARAS_GCC_TOOLCHAIN \"${PARAS_GCC_TOOLCHAIN}\"
#define PARAS_GCC_LIBDIR \"${PARAS_GCC_LIBDIR}\"
#define PARAS_BUFFERS_DEFAULT ${PARAS_BUFFERS_DEFAULT}
#endif
")
	endif()
endif()

configure_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/include/paras/ParaSVersionConfig.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/include/paras/ParaSVersionConfig.hpp
  @ONLY
)

install(
  FILES
    ${CMAKE_CURRENT_BINARY_DIR}/include/paras/ParaSVersionConfig.hpp
  DESTINATION include/paras
)

add_subdirectory(include)
add_subdirectory(src)


include(CMakePackageConfigHelpers)

set(PARAS_INSTALL_CMAKE_DIR "lib/cmake/paras" CACHE PATH "Install path for CMake config files")
set(PARAS_INSTALL_COMPILER_DIR bin)

configure_package_config_file(
  ${PROJECT_SOURCE_DIR}/cmake/paras-config.cmake.in
  ${PROJECT_BINARY_DIR}/paras-config.cmake
  INSTALL_DESTINATION ${PARAS_INSTALL_CMAKE_DIR}
  PATH_VARS
    PARAS_INSTALL_COMPILER_DIR
)

write_basic_package_version_file(
  ${PROJECT_BINARY_DIR}/paras-config-version.cmake
  VERSION ${PARAS_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  ${PROJECT_SOURCE_DIR}/include/paras/ParaSVersion.hpp
  DESTINATION include/paras
)

install(FILES
  ${PROJECT_BINARY_DIR}/paras-config.cmake
  ${PROJECT_BINARY_DIR}/paras-config-version.cmake
  DESTINATION ${PARAS_INSTALL_CMAKE_DIR}
)

install(EXPORT install_exports
  FILE paras-targets.cmake
  #  NAMESPACE paras::
  DESTINATION ${PARAS_INSTALL_CMAKE_DIR}
)

mark_as_advanced(PARAS_INSTALL_CMAKE_DIR)

message(STATUS "ParaSCC CMake configuration installed to ${PARAS_INSTALL_CMAKE_DIR}")

message(STATUS "==================================================")
