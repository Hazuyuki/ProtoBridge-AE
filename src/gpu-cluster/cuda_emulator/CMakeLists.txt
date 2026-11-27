cmake_minimum_required(VERSION 3.10)
project(cuda_emulator C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

add_library(cuda_emulator SHARED
  c/memory_manager.c
  c/trace_writer.c
  c/intercept_cuda_driver.c
  c/intercept_cuda_runtime.c
  c/intercept_cublas.c
  c/intercept_nccl.c
)

target_include_directories(cuda_emulator PRIVATE ${CMAKE_SOURCE_DIR}/c)
target_link_libraries(cuda_emulator rt pthread)

set_target_properties(cuda_emulator PROPERTIES
  C_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON
  OUTPUT_NAME cuda_emulator
  NO_SONAME ON
)

target_compile_definitions(cuda_emulator PRIVATE _GNU_SOURCE)

# Version script: defines symbol namespaces matching real CUDA libraries
# (libcublas.so.12, libcublasLt.so.12, libcudart.so.12) so LD_PRELOAD
# can properly override versioned symbols.
target_link_options(cuda_emulator PRIVATE
  -Wl,--version-script=${CMAKE_SOURCE_DIR}/c/libcuda_emulator.ver)

# Post-build: create symlinks so dlopen("libcuda.so.1") and
# dlopen("libcudart.so.12") find our emulator library.
add_custom_command(TARGET cuda_emulator POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E create_symlink
    libcuda_emulator.so ${CMAKE_CURRENT_BINARY_DIR}/libcuda.so.1
  COMMAND ${CMAKE_COMMAND} -E create_symlink
    libcuda_emulator.so ${CMAKE_CURRENT_BINARY_DIR}/libcudart.so.12
  COMMAND ${CMAKE_COMMAND} -E create_symlink
    libcuda_emulator.so ${CMAKE_CURRENT_BINARY_DIR}/libnccl.so.2
  COMMAND ${CMAKE_COMMAND} -E create_symlink
    libcuda_emulator.so ${CMAKE_CURRENT_BINARY_DIR}/libcublas.so.12
  COMMAND ${CMAKE_COMMAND} -E create_symlink
    libcuda_emulator.so ${CMAKE_CURRENT_BINARY_DIR}/libcublasLt.so.12
  COMMENT "Creating symlinks for LD_LIBRARY_PATH redirect"
)

install(TARGETS cuda_emulator LIBRARY DESTINATION lib)