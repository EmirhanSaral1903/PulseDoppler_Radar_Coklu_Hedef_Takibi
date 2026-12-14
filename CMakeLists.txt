cmake_minimum_required(VERSION 3.16)
project(PulseDopplerRadar LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(RADAR_OPENMP "OpenMP ile paralel sinyal isleme" ON)
option(RADAR_NATIVE "-march=native ile derle" ON)

# Eigen: once CMake paketi, bulunamazsa bilinen include yollari
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  find_path(EIGEN3_INCLUDE_DIR Eigen/Dense
    PATHS ${EIGEN3_ROOT} $ENV{EIGEN3_ROOT} /usr/include/eigen3 /usr/local/include/eigen3
          C:/msys64/ucrt64/include/eigen3 C:/msys64/mingw64/include/eigen3)
  if(NOT EIGEN3_INCLUDE_DIR)
    message(FATAL_ERROR "Eigen3 bulunamadi. -DEIGEN3_ROOT=<yol> verin.")
  endif()
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES ${EIGEN3_INCLUDE_DIR})
endif()

add_library(radar
  src/fft.cpp
  src/waveform.cpp
  src/scene.cpp
  src/processing.cpp
  src/cfar.cpp
  src/tracking/models.cpp
  src/tracking/imm.cpp
  src/tracking/hungarian.cpp
  src/tracking/tracker.cpp
  src/tracking/metrics.cpp
)
target_include_directories(radar PUBLIC include)
target_link_libraries(radar PUBLIC Eigen3::Eigen)

if(MSVC)
  target_compile_options(radar PUBLIC /W3 /O2)
else()
  target_compile_options(radar PUBLIC -Wall -Wextra -Wno-unused-parameter)
  if(RADAR_NATIVE)
    target_compile_options(radar PUBLIC -march=native)
  endif()
  if(CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_options(radar PUBLIC -O3)
  endif()
endif()

if(RADAR_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(radar PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(radar PUBLIC RADAR_HAVE_OPENMP=1)
  endif()
endif()

foreach(app radar_sim radar_bench radar_realdata)
  add_executable(${app} apps/${app}.cpp)
  target_link_libraries(${app} PRIVATE radar)
endforeach()

enable_testing()
add_executable(radar_tests tests/test_main.cpp)
target_link_libraries(radar_tests PRIVATE radar)
add_test(NAME radar_tests COMMAND radar_tests)

# MinGW: calistirilabilirler DLL aramadan calissin
if(MINGW)
  foreach(t radar_sim radar_bench radar_realdata radar_tests)
    target_link_options(${t} PRIVATE -static)
  endforeach()
endif()
