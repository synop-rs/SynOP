cmake_minimum_required(VERSION 3.20)
project(synop_cpp VERSION 0.1.0 LANGUAGES C CXX)

include(CTest)
include(GNUInstallDirs)

set(SYNOP_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(SYNOP_FFI_LIB_DIR "${SYNOP_REPO_ROOT}/target/debug" CACHE PATH "Directory containing libsynop_ffi")

find_library(SYNOP_FFI_LIBRARY
    NAMES synop_ffi
    PATHS "${SYNOP_FFI_LIB_DIR}"
    NO_DEFAULT_PATH
    REQUIRED
)

add_library(synop_cpp INTERFACE)
add_library(SynOP::synop ALIAS synop_cpp)
target_include_directories(synop_cpp INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${SYNOP_REPO_ROOT}/generated/include"
)
target_link_libraries(synop_cpp INTERFACE "${SYNOP_FFI_LIBRARY}" m)
target_compile_features(synop_cpp INTERFACE cxx_std_20)

install(DIRECTORY include/synop DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY ${SYNOP_REPO_ROOT}/generated/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

if(BUILD_TESTING)
    # 1. Pure C99 strict pedantic ABI test
    add_executable(synop_c99_smoke tests/c99_smoke.c)
    target_include_directories(synop_c99_smoke PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${SYNOP_REPO_ROOT}/generated/include"
    )
    target_link_libraries(synop_c99_smoke PRIVATE "${SYNOP_FFI_LIBRARY}" m)
    set_target_properties(synop_c99_smoke PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_c99_smoke PRIVATE -Wall -Wextra -Werror -pedantic)
    add_test(NAME synop_c99_smoke COMMAND synop_c99_smoke)

    # 2. Standard C++20 RAII + CRTP + Safety + RL smoke test
    add_executable(synop_cpp20_smoke tests/cpp20_smoke.cpp)
    target_link_libraries(synop_cpp20_smoke PRIVATE SynOP::synop)
    set_target_properties(synop_cpp20_smoke PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_cpp20_smoke PRIVATE -Wall -Wextra -Werror)
    add_test(NAME synop_cpp20_smoke COMMAND synop_cpp20_smoke)

    # 3. C++20 -fno-exceptions -fno-rtti smoke test (embedded / game engine / HPC strict mode)
    add_executable(synop_cpp20_no_except_no_rtti_smoke tests/cpp20_smoke.cpp)
    target_link_libraries(synop_cpp20_no_except_no_rtti_smoke PRIVATE SynOP::synop)
    set_target_properties(synop_cpp20_no_except_no_rtti_smoke PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_cpp20_no_except_no_rtti_smoke PRIVATE
        -Wall -Wextra -Werror -fno-exceptions -fno-rtti
    )
    add_test(NAME synop_cpp20_no_except_no_rtti_smoke COMMAND synop_cpp20_no_except_no_rtti_smoke)

    # 4. Stage 1 Foundation (dtype + opschema) & Layer 0 HAL tests (standard + no-except/no-rtti)
    add_executable(synop_foundation_hal_test tests/foundation_hal_test.cpp)
    target_link_libraries(synop_foundation_hal_test PRIVATE SynOP::synop)
    set_target_properties(synop_foundation_hal_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_foundation_hal_test PRIVATE -Wall -Wextra -Werror)
    add_test(NAME synop_foundation_hal_test COMMAND synop_foundation_hal_test)

    add_executable(synop_foundation_hal_no_except_test tests/foundation_hal_test.cpp)
    target_link_libraries(synop_foundation_hal_no_except_test PRIVATE SynOP::synop)
    set_target_properties(synop_foundation_hal_no_except_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_foundation_hal_no_except_test PRIVATE
        -Wall -Wextra -Werror -fno-exceptions -fno-rtti
    )
    add_test(NAME synop_foundation_hal_no_except_test COMMAND synop_foundation_hal_no_except_test)

    # 5. Stage 2 Layer 1 & 2 (compute, dist, graph, linalg/sparse/spatial, io) tests
    add_executable(synop_layer1_2_test tests/layer1_2_test.cpp)
    target_link_libraries(synop_layer1_2_test PRIVATE SynOP::synop)
    set_target_properties(synop_layer1_2_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_layer1_2_test PRIVATE -Wall -Wextra -Werror)
    add_test(NAME synop_layer1_2_test COMMAND synop_layer1_2_test)

    add_executable(synop_layer1_2_no_except_test tests/layer1_2_test.cpp)
    target_link_libraries(synop_layer1_2_no_except_test PRIVATE SynOP::synop)
    set_target_properties(synop_layer1_2_no_except_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_layer1_2_no_except_test PRIVATE
        -Wall -Wextra -Werror -fno-exceptions -fno-rtti
    )
    add_test(NAME synop_layer1_2_no_except_test COMMAND synop_layer1_2_no_except_test)

    # 6. Stage 3 Layer 3 (autograd, nn, vision, audio, three_d, inspect) tests
    add_executable(synop_layer3_test tests/layer3_test.cpp)
    target_link_libraries(synop_layer3_test PRIVATE SynOP::synop)
    set_target_properties(synop_layer3_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_layer3_test PRIVATE -Wall -Wextra -Werror)
    add_test(NAME synop_layer3_test COMMAND synop_layer3_test)

    add_executable(synop_layer3_no_except_test tests/layer3_test.cpp)
    target_link_libraries(synop_layer3_no_except_test PRIVATE SynOP::synop)
    set_target_properties(synop_layer3_no_except_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_layer3_no_except_test PRIVATE
        -Wall -Wextra -Werror -fno-exceptions -fno-rtti
    )
    add_test(NAME synop_layer3_no_except_test COMMAND synop_layer3_no_except_test)

    # 7. Stage 4 Layer 4-6 (model, serve, framework, rl) tests
    add_executable(synop_layer4_6_test tests/layer4_6_test.cpp)
    target_link_libraries(synop_layer4_6_test PRIVATE SynOP::synop)
    set_target_properties(synop_layer4_6_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_layer4_6_test PRIVATE -Wall -Wextra -Werror)
    add_test(NAME synop_layer4_6_test COMMAND synop_layer4_6_test)

    add_executable(synop_layer4_6_no_except_test tests/layer4_6_test.cpp)
    target_link_libraries(synop_layer4_6_no_except_test PRIVATE SynOP::synop)
    set_target_properties(synop_layer4_6_no_except_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_layer4_6_no_except_test PRIVATE
        -Wall -Wextra -Werror -fno-exceptions -fno-rtti
    )
    add_test(NAME synop_layer4_6_no_except_test COMMAND synop_layer4_6_no_except_test)

    # 8. Unreal Engine 5 (UE 5.3+) native C++20 adapter test (macro-polluted -fno-exceptions -fno-rtti)
    add_executable(synop_ue5_adapter_no_except_test tests/ue5_adapter_test.cpp)
    target_include_directories(synop_ue5_adapter_no_except_test PRIVATE
        "${SYNOP_REPO_ROOT}/unreal/Plugins/SynOP/Source/SynOPRuntime/Public"
    )
    target_link_libraries(synop_ue5_adapter_no_except_test PRIVATE SynOP::synop)
    set_target_properties(synop_ue5_adapter_no_except_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_ue5_adapter_no_except_test PRIVATE
        -Wall -Wextra -Werror -fno-exceptions -fno-rtti
    )
    add_test(NAME synop_ue5_adapter_no_except_test COMMAND synop_ue5_adapter_no_except_test)

    # 9. Interop Axis 1 (`synop-translate`) C99 FFI + C++20 RAII tests (standard + no-except/no-rtti)
    add_executable(synop_translate_test tests/translate_test.cpp)
    target_link_libraries(synop_translate_test PRIVATE SynOP::synop)
    set_target_properties(synop_translate_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_translate_test PRIVATE -Wall -Wextra -Werror)
    add_test(NAME synop_translate_test COMMAND synop_translate_test)

    add_executable(synop_translate_no_except_test tests/translate_test.cpp)
    target_link_libraries(synop_translate_no_except_test PRIVATE SynOP::synop)
    set_target_properties(synop_translate_no_except_test PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
        BUILD_RPATH "${SYNOP_FFI_LIB_DIR}"
    )
    target_compile_options(synop_translate_no_except_test PRIVATE
        -Wall -Wextra -Werror -fno-exceptions -fno-rtti
    )
    add_test(NAME synop_translate_no_except_test COMMAND synop_translate_no_except_test)
endif()
