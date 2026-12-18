cmake_minimum_required(VERSION 3.18)
project(synop_jni LANGUAGES C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

if(NOT DEFINED SYNOP_REPO_ROOT OR "${SYNOP_REPO_ROOT}" STREQUAL "")
    get_filename_component(SYNOP_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
endif()

add_library(synop_jni SHARED
    synop_jni.c
)

target_compile_options(synop_jni PRIVATE
    -std=c99
    -Wall
    -Wextra
    -Werror
)

target_include_directories(synop_jni PRIVATE
    "${SYNOP_REPO_ROOT}/cpp/include"
    "${SYNOP_REPO_ROOT}/generated/include"
)

if(NOT ANDROID)
    if(NOT DEFINED JAVA_HOME OR "${JAVA_HOME}" STREQUAL "")
        if(DEFINED ENV{JAVA_HOME})
            set(JAVA_HOME "$ENV{JAVA_HOME}")
        endif()
    endif()
    if(NOT JAVA_HOME)
        message(FATAL_ERROR "JAVA_HOME must be specified to locate jni.h")
    endif()

    target_include_directories(synop_jni PRIVATE
        "${JAVA_HOME}/include"
    )
    if(APPLE)
        target_include_directories(synop_jni PRIVATE "${JAVA_HOME}/include/darwin")
    elseif(UNIX)
        target_include_directories(synop_jni PRIVATE "${JAVA_HOME}/include/linux")
    elseif(WIN32)
        target_include_directories(synop_jni PRIVATE "${JAVA_HOME}/include/win32")
    endif()
endif()

# Locate libsynop_ffi shared library.
set(SYNOP_FFI_LIB "")
if(DEFINED SYNOP_FFI_LIBRARY AND EXISTS "${SYNOP_FFI_LIBRARY}")
    set(SYNOP_FFI_LIB "${SYNOP_FFI_LIBRARY}")
elseif(ANDROID)
    set(_android_candidates
        "${SYNOP_REPO_ROOT}/jvm/synop-android/src/main/jniLibs/${ANDROID_ABI}/libsynop_ffi.so"
        "${CMAKE_CURRENT_SOURCE_DIR}/../src/main/jniLibs/${ANDROID_ABI}/libsynop_ffi.so"
        "${SYNOP_REPO_ROOT}/jvm/synop-jni/src/main/jniLibs/${ANDROID_ABI}/libsynop_ffi.so"
    )
    foreach(_cand IN LISTS _android_candidates)
        if(EXISTS "${_cand}")
            set(SYNOP_FFI_LIB "${_cand}")
            break()
        endif()
    endforeach()
else()
    set(_ffi_name "${CMAKE_SHARED_LIBRARY_PREFIX}synop_ffi${CMAKE_SHARED_LIBRARY_SUFFIX}")
    if(EXISTS "${SYNOP_REPO_ROOT}/target/debug/${_ffi_name}")
        set(SYNOP_FFI_LIB "${SYNOP_REPO_ROOT}/target/debug/${_ffi_name}")
    elseif(EXISTS "${SYNOP_REPO_ROOT}/target/release/${_ffi_name}")
        set(SYNOP_FFI_LIB "${SYNOP_REPO_ROOT}/target/release/${_ffi_name}")
    endif()
endif()

if("${SYNOP_FFI_LIB}" STREQUAL "")
    message(FATAL_ERROR
        "Could not locate libsynop_ffi shared library (searched under SYNOP_REPO_ROOT=${SYNOP_REPO_ROOT})."
    )
endif()

get_filename_component(SYNOP_FFI_DIR "${SYNOP_FFI_LIB}" DIRECTORY)

target_link_directories(synop_jni PRIVATE "${SYNOP_FFI_DIR}")
target_link_libraries(synop_jni PRIVATE synop_ffi)
set_target_properties(synop_jni PROPERTIES
    LINK_DEPENDS "${SYNOP_FFI_LIB}"
)

if(UNIX AND NOT ANDROID)
    if(APPLE)
        set_target_properties(synop_jni PROPERTIES
            BUILD_RPATH "${SYNOP_FFI_DIR}"
            INSTALL_RPATH "@loader_path"
        )
    else()
        set_target_properties(synop_jni PROPERTIES
            BUILD_RPATH "${SYNOP_FFI_DIR}"
            INSTALL_RPATH "$ORIGIN"
        )
    endif()
endif()
