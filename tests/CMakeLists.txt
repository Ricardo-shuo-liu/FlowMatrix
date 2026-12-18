include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(
  core_test
  test_tensor.cc
  test_autograd_meta.cc
  test_ops_add.cc
  test_ops_mul.cc
  test_tensor_view.cc
  test_infermeta.cc
  test_main.cc
)

target_link_libraries(
  core_test 
  gtest_main
  gtest
  flowmatrix_lib
)
target_include_directories(core_test PRIVATE ${PROJECT_SOURCE_DIR}/Include)
include(GoogleTest)
gtest_discover_tests(core_test)
