cmake_minimum_required(VERSION 3.30)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
project(SequenceAligner C)

option(ENABLE_AUTOFDO "Enable AutoFDO sample profiling" OFF)
option(AUTOFDO_COLLECT "Build for AutoFDO collection" OFF)

set(AUTOFDO_PROFILE "" CACHE FILEPATH "AutoFDO sample profile")
set(ARCH_LEVEL "native" CACHE STRING "Architecture level")

set(CMAKE_C_STANDARD 23)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/src/*.c")
add_executable(seqalign ${SOURCES})
target_include_directories(
  seqalign PRIVATE ${CMAKE_SOURCE_DIR}/src
                   ${CMAKE_SOURCE_DIR}/src/third_party/clix)
target_compile_options(seqalign PRIVATE -Wall -Wextra -march=${ARCH_LEVEL})

find_library(MATH_LIBS m)
if(MATH_LIBS)
    target_link_libraries(seqalign PRIVATE ${MATH_LIBS})
endif()

set(IS_MINGW FALSE)
set(IS_MSYS2 FALSE)
set(HDF5_TARGET hdf5::hdf5)
if("$ENV{MSYSTEM}" STREQUAL "UCRT64")
  set(IS_MSYS2 TRUE)
  set(ZLIB_USE_STATIC_LIBS ON)
  set(HDF5_USE_STATIC_LIBRARIES TRUE)
  set(HDF5_TARGET hdf5-static -static winpthread)
elseif(MINGW)
  set(IS_MINGW TRUE)
  string(LENGTH "${CMAKE_INSTALL_LIBDIR}" ____unused)
  string(LENGTH "${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES}" ____unused)
  list(GET CMAKE_FIND_ROOT_PATH 0 DLL_PREFIX)
  set(ZLIB_USE_STATIC_LIBS ON)
  set(HDF5_USE_STATIC_LIBRARIES TRUE)
  set(HDF5_DIR "${DLL_PREFIX}/cmake/hdf5")
  set(HDF5_TARGET hdf5-static -static winpthread)
endif()

find_package(ZLIB REQUIRED)
target_link_libraries(seqalign PRIVATE ZLIB::ZLIB)

find_package(HDF5 REQUIRED COMPONENTS C)

if(IS_MINGW)
  get_target_property(_hdf5_libs hdf5-static INTERFACE_LINK_LIBRARIES)
  list(TRANSFORM _hdf5_libs REPLACE "^\\$<LINK_ONLY:libaec::sz-shared>$"
                                    "$<LINK_ONLY:libaec::sz-static>")
  list(TRANSFORM _hdf5_libs REPLACE "^\\$<LINK_ONLY:libaec::aec-shared>$"
                                    "$<LINK_ONLY:libaec::aec-static>")
  set_property(TARGET hdf5-static PROPERTY INTERFACE_LINK_LIBRARIES
                                           "${_hdf5_libs}")
  target_compile_definitions(seqalign PRIVATE MINGW_LIBSZ)
endif()

target_link_libraries(seqalign PRIVATE ${HDF5_TARGET})

set(CUDA_NVCC "")
if(NOT IS_MINGW)
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    set(CUDA_NVCC "${CUDAToolkit_NVCC_EXECUTABLE}")
  else()
    message(STATUS "CUDA Toolkit not found, using cached kernels")
  endif()
endif()

set(CUDA_KERNELS "${CMAKE_BINARY_DIR}/generated/kernels.fatbin")
add_custom_target(
  kernels
  COMMAND
    "${CMAKE_COMMAND}" "-DNVCC=${CUDA_NVCC}" "-DROOT=${CMAKE_SOURCE_DIR}"
    "-DSRC=${CMAKE_SOURCE_DIR}/src/bio/kernels.cu"
    "-DOUTPUT=${CMAKE_SOURCE_DIR}/src/generated/kernels.fatbin"
    "-DCOPY=${CUDA_KERNELS}" -P
    "${CMAKE_SOURCE_DIR}/script/BuildCudaKernels.cmake"
  BYPRODUCTS "${CUDA_KERNELS}"
  COMMENT "Building CUDA object generated/kernels.fatbin"
  VERBATIM)
add_dependencies(seqalign kernels)
target_compile_definitions(seqalign PRIVATE "KERNELS_PATH=\"${CUDA_KERNELS}\"")

if(CMAKE_C_COMPILER_ID MATCHES "Clang")
  target_compile_options(seqalign PRIVATE -Wno-ignored-attributes -flto=thin)
  target_link_options(seqalign PRIVATE -fuse-ld=lld -flto=thin
                      -Wl,--thinlto-cache-dir=${CMAKE_BINARY_DIR}/thinlto-cache)
  if(ENABLE_AUTOFDO)
    if(AUTOFDO_COLLECT)
      target_compile_options(
        seqalign PRIVATE -gline-tables-only -fdebug-info-for-profiling
                         -funique-internal-linkage-names)
    elseif(AUTOFDO_PROFILE)
      if(NOT EXISTS "${AUTOFDO_PROFILE}")
        message(FATAL_ERROR "AutoFDO profile not found: ${AUTOFDO_PROFILE}")
      endif()
      target_compile_options(
        seqalign
        PRIVATE -gline-tables-only
                -fdebug-info-for-profiling
                -funique-internal-linkage-names
                -fprofile-sample-use=${AUTOFDO_PROFILE}
                -fsample-profile-use-profi)
      message(STATUS "AutoFDO profile: ${AUTOFDO_PROFILE}")
    else()
      message(FATAL_ERROR "ENABLE_AUTOFDO requires either AUTOFDO_COLLECT=ON "
                          "or AUTOFDO_PROFILE=<profile>")
    endif()
  endif()
else()
  target_link_options(seqalign PRIVATE -flto=auto)
  target_compile_options(seqalign PRIVATE -flto=auto)
endif()

install(TARGETS seqalign RUNTIME DESTINATION .)
install(FILES "${CMAKE_SOURCE_DIR}/LICENSE" "${CMAKE_SOURCE_DIR}/README.md"
        DESTINATION .)

set(CPACK_PACKAGE_NAME "SequenceAligner")
set(CPACK_PACKAGE_VENDOR "Jakov Dragičević")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY
    "High-performance all-vs-all pairwise sequence alignment tool")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_SOURCE_DIR}/LICENSE")
set(CPACK_RESOURCE_FILE_README "${CMAKE_SOURCE_DIR}/README.md")
set(CPACK_PACKAGE_DIRECTORY "${CMAKE_SOURCE_DIR}/release")

if(IS_MSYS2 OR IS_MINGW)
  set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_NAME}-windows-${ARCH_LEVEL}")
  set(CPACK_GENERATOR "ZIP")
else()
  set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_NAME}-linux-${ARCH_LEVEL}")
  set(CPACK_GENERATOR "TGZ")
endif()

include(CPack)
