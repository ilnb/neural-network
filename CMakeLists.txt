cmake_minimum_required(VERSION 3.30)

# for v4.3.6
set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "451f2fe2-a8a2-47c3-bc32-94786d8fc91b")

project(neural-net LANGUAGES CXX)

find_package(OpenMP REQUIRED)
string(APPEND CMAKE_CXX_FLAGS " ${OpenMP_CXX_FLAGS}")

set(CMAKE_CXX_MODULE_STD ON)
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
  src/modules/base.cpp
  src/autograd/functions.cpp
  src/optims/optims.cpp
  src/data/data.cpp
  src/data/split.cpp
  src/modules/batchnorm.cpp
  src/modules/conv.cpp
  src/modules/conv_detail.cpp
  src/modules/maxpool2d.cpp
  src/modules/sequential.cpp
  src/serial/checkpoint.cpp
)

target_sources(neural
  PUBLIC
    FILE_SET CXX_MODULES FILES
      src/activations/activations.cppm
      src/autograd/autograd.cppm
      src/autograd/grad_mode.cppm
      src/data/data.cppm
      src/data/dataset.cppm
      src/data/split.cppm
      src/data/subset.cppm
      src/data/tensor_dataset.cppm
      src/loss/loss.cppm
      src/modules/base.cppm
      src/modules/batchnorm.cppm
      src/modules/conv2d.cppm
      src/modules/conv_detail.cppm
      src/modules/dropout.cppm
      src/modules/flatten.cppm
      src/modules/linear.cppm
      src/modules/maxpool2d.cppm
      src/modules/modules.cppm
      src/modules/relu.cppm
      src/modules/sequential.cppm
      src/modules/sigmoid.cppm
      src/modules/softmax.cppm
      src/nn.cppm
      src/optims/optims.cppm
      src/regularization/regularization.cppm
      src/serial/serial.cppm
      src/tensor/detail.cppm
      src/tensor/impl.cppm
      src/tensor/core.cppm
      src/tensor/tensor.cppm
)

add_compile_options(
  -Wall
  -Wextra
)

target_compile_features(neural PUBLIC cxx_std_26)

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
