include(FetchContent)

# eigen
FetchContent_Declare(
  eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen
  GIT_TAG 5.0.1
  GIT_SHALLOW TRUE
)

# nanoflann
FetchContent_Declare(
  nanoflann
  GIT_REPOSITORY https://github.com/jlblancoc/nanoflann
  GIT_TAG v1.9.0
  GIT_SHALLOW TRUE
)

# pybind11
FetchContent_Declare(
  pybind11
  GIT_REPOSITORY https://github.com/pybind/pybind11
  GIT_TAG v3.0.1
  GIT_SHALLOW TRUE
)

# tinybvh (header-only; download only the library headers to avoid cloning ~500 MB of demo assets)
set(TINYBVH_COMMIT "58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2")
set(TINYBVH_BASE_URL "https://raw.githubusercontent.com/jbikker/tinybvh/${TINYBVH_COMMIT}")
set(TINYBVH_INCLUDE_DIR "${CMAKE_BINARY_DIR}/_deps/tinybvh-src")
file(MAKE_DIRECTORY "${TINYBVH_INCLUDE_DIR}")

set(TINYBVH_HEADERS
  "tiny_bvh.h:3e19ae7e4dd587d6392bf0fe61cc99efac765633ec1e565689a10a494495fdb7"
  "tiny_bvh_base.h:60b9ae208661f2ec6910049678499cb00abf74fb4c7b9aa7805ff9f83879e187"
  "tiny_bvh_x86_float.h:568cb93ff178e12a29e3c3be72f818190bb338f612ed08da3992ac1d356c0734"
  "tiny_bvh_x86_double.h:aed9ffa75a06f667ac33dd0d37c6f6f0860395db36c804e334d9e17734a58f5f"
  "tiny_bvh_arm_float.h:c6536e678bc12cb66751f77ffc939aac0b15a3fc4826beb6fc29d616fc601a86"
  "tiny_bvh_arm_double.h:941d0682af0c8cddc632b9284311b9b40d2bd83feeee8186059aa2a01a7075e0"
)

foreach(entry IN LISTS TINYBVH_HEADERS)
  string(REPLACE ":" ";" pair "${entry}")
  list(GET pair 0 header_name)
  list(GET pair 1 header_sha256)
  set(header_dest "${TINYBVH_INCLUDE_DIR}/${header_name}")
  if(NOT EXISTS "${header_dest}")
    file(DOWNLOAD
      "${TINYBVH_BASE_URL}/${header_name}"
      "${header_dest}"
      EXPECTED_HASH SHA256=${header_sha256}
      STATUS download_status
    )
    list(GET download_status 0 status_code)
    if(NOT status_code EQUAL 0)
      list(GET download_status 1 error_message)
      file(REMOVE "${header_dest}")
      message(FATAL_ERROR "Failed to download ${header_name} from tinybvh: ${error_message}")
    endif()
  endif()
endforeach()

# Work around MSVC C2131 in tinybvh 58439efd (fixed upstream on dev):
# non-static constexpr local STACK used as an array bound inside lambdas in MBVH::BlockLayoutParallel.
set(TINYBVH_BASE_HEADER "${TINYBVH_INCLUDE_DIR}/tiny_bvh_base.h")
file(READ "${TINYBVH_BASE_HEADER}" _tinybvh_base_content)
string(REPLACE
  "\tconstexpr uint32_t maxDepth = 16, STACK = M * TINYBVH_STACK_SIZE + M + 1;"
  "\tstatic constexpr uint32_t maxDepth = 16, STACK = M * TINYBVH_STACK_SIZE + M + 1;"
  _tinybvh_base_patched "${_tinybvh_base_content}"
)
if(NOT _tinybvh_base_patched STREQUAL _tinybvh_base_content)
  file(WRITE "${TINYBVH_BASE_HEADER}" "${_tinybvh_base_patched}")
endif()

add_library(tinybvh INTERFACE)
add_library(tinybvh::tinybvh ALIAS tinybvh)
target_include_directories(tinybvh SYSTEM INTERFACE "${TINYBVH_INCLUDE_DIR}")

# eigen
set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "Disable Eigen pkg-config")
set(EIGEN_BUILD_TESTING OFF CACHE BOOL "Disable Eigen testing")
set(BUILD_TESTING OFF CACHE BOOL "Disable testing")

# nanoflann
set(NANOFLANN_BUILD_EXAMPLES OFF CACHE BOOL "Disable nanoflann examples" FORCE)
set(NANOFLANN_BUILD_TESTS OFF CACHE BOOL "Disable nanoflann tests" FORCE)
set(BUILD_BENCHMARKS OFF CACHE BOOL "Disable nanoflann benchmarks" FORCE)

# pybind11
set(PYBIND11_TEST OFF CACHE BOOL "Disable pybind11 tests")

FetchContent_MakeAvailable(eigen nanoflann pybind11)
