cmake_minimum_required(VERSION 3.16)
project(layout_audit LANGUAGES CXX)

find_path(BOOST_INCLUDE_DIR boost/multiprecision/cpp_int.hpp)
if(NOT BOOST_INCLUDE_DIR)
  message(FATAL_ERROR "Install the Boost headers or set BOOST_INCLUDE_DIR")
endif()
find_package(OpenSSL 1.1 REQUIRED COMPONENTS Crypto)
foreach(tool IN ITEMS querygrid retain)
  add_executable(${tool} ${tool}.cpp)
  target_compile_features(${tool} PRIVATE cxx_std_17)
  target_include_directories(${tool} SYSTEM PRIVATE "${BOOST_INCLUDE_DIR}")
  target_link_libraries(${tool} PRIVATE OpenSSL::Crypto)
  if(MSVC)
    target_compile_options(${tool} PRIVATE /fp:strict /W4)
  else()
    target_compile_options(${tool} PRIVATE -fno-fast-math -ffp-contract=off
                                          -Wall -Wextra)
  endif()
endforeach()

find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(retain PRIVATE OpenMP::OpenMP_CXX)
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 3.8 REQUIRED COMPONENTS Interpreter)
  add_test(NAME generated_layouts
    COMMAND "${Python3_EXECUTABLE}" -IB "${CMAKE_CURRENT_SOURCE_DIR}/test.py"
            "$<TARGET_FILE:querygrid>")
  add_test(NAME generated_retention
    COMMAND "${Python3_EXECUTABLE}" -IB "${CMAKE_CURRENT_SOURCE_DIR}/test-retain.py"
            "$<TARGET_FILE:retain>")
endif()
