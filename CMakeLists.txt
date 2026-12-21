cmake_minimum_required(VERSION 3.25)
project(neural-net LANGUAGES CXX)

find_package(OpenMP REQUIRED)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  string(APPEND CMAKE_CXX_FLAGS " -freflection-latest")
else()
  string(APPEND CMAKE_CXX_FLAGS " -freflection")
endif()

set(NN_DTYPE "float" CACHE STRING "Type of NN::dtype")
set_property(CACHE NN_DTYPE PROPERTY STRINGS float double)
if(NOT NN_DTYPE MATCHES "^(float|double)$")
  message(FATAL_ERROR "NN_DTYPE must be 'float' or 'double', got ${NN_DTYPE}")
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(neural SHARED
  src/tensor/detail.cpp
  src/tensor/tensor.cpp
  src/activations/activations.cpp
  src/regularization/regularization.cpp
  src/loss/loss.cpp
  src/autograd/functions.cpp
  src/optims/optims.cpp
  src/data/data.cpp
  src/data/split.cpp
  src/module/batchnorm.cpp
  src/module/conv.cpp
  src/module/conv_detail.cpp
  src/module/maxpool2d.cpp
  src/module/sequential.cpp
  src/serial/checkpoint.cpp
)

add_compile_options(
  -Wall
  -Wextra
)

target_compile_features(neural PUBLIC cxx_std_26)

target_include_directories(neural
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(neural PUBLIC NN_DTYPE=${NN_DTYPE})

target_link_libraries(neural PUBLIC OpenMP::OpenMP_CXX)

set(NN_TESTS
  act
  autograd
  batchnorm
  conv
  data
  loss
  regularization
  serial
  tensor
)

set(NN_DEMOS
  sgd
  xor
  load
  digits_mlp
  digits_cnn
  mnist_cnn
)

# O1 for tests and demos, because it doesn't matter
set(NN_AUX_OPTIMIZE $<$<NOT:$<CONFIG:Debug>>:-O1>)

foreach(stem IN LISTS NN_TESTS)
  add_executable(test_${stem} tests/${stem}.cpp)
  target_link_libraries(test_${stem} PRIVATE neural)
  target_compile_options(test_${stem} PRIVATE ${NN_AUX_OPTIMIZE})
endforeach()

foreach(stem IN LISTS NN_DEMOS)
  add_executable(demo_${stem} demos/${stem}.cpp)
  target_link_libraries(demo_${stem} PRIVATE neural)
  target_compile_options(demo_${stem} PRIVATE ${NN_AUX_OPTIMIZE})
endforeach()
