cmake_minimum_required(VERSION 3.16)
project(g1_native_control LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(UNITREE_SDK2_DIR "/home/jykd/unitree_sdk2" CACHE PATH
    "Path to a current, clean unitree_sdk2 source checkout")
if(NOT EXISTS "${UNITREE_SDK2_DIR}/CMakeLists.txt")
  message(FATAL_ERROR "unitree_sdk2 not found at ${UNITREE_SDK2_DIR}")
endif()

# Build only the SDK target. In particular, do not compile or depend on the
# examples or the patched Python SDK vendored elsewhere in unitree_g1_vibes.
set(BUILD_EXAMPLES OFF CACHE BOOL "Build Unitree examples" FORCE)
add_subdirectory("${UNITREE_SDK2_DIR}"
                 "${CMAKE_CURRENT_BINARY_DIR}/unitree_sdk2" EXCLUDE_FROM_ALL)

add_executable(g1_suspended_right_leg_userctrl_test
  g1_suspended_right_leg_userctrl_test.cpp)
target_link_libraries(g1_suspended_right_leg_userctrl_test PRIVATE unitree_sdk2)
target_compile_options(g1_suspended_right_leg_userctrl_test PRIVATE
  -Wall -Wextra -Wpedantic)

set_target_properties(g1_suspended_right_leg_userctrl_test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
