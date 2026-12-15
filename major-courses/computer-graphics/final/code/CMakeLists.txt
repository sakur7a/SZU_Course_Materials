cmake_minimum_required(VERSION 3.16)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    # 解压后的 code 目录也可直接配置，保留显式工具链优先级。
    if(DEFINED ENV{VCPKG_ROOT} AND NOT DEFINED CMAKE_TOOLCHAIN_FILE AND NOT DEFINED ENV{CMAKE_TOOLCHAIN_FILE})
        set(CMAKE_TOOLCHAIN_FILE "$ENV{VCPKG_ROOT}/scripts/buildsystems/vcpkg.cmake" CACHE FILEPATH "")
    endif()
    if(DEFINED ENV{VCPKG_DEFAULT_TRIPLET} AND NOT DEFINED VCPKG_TARGET_TRIPLET)
        set(VCPKG_TARGET_TRIPLET "$ENV{VCPKG_DEFAULT_TRIPLET}" CACHE STRING "")
    endif()
    project(szu_yuehai_campus LANGUAGES C CXX)
    find_package(glad CONFIG REQUIRED)
    find_package(glfw3 CONFIG REQUIRED)
    find_package(glm CONFIG REQUIRED)
    enable_testing()
    set(campus_target szu-campus)
else()
    set(campus_target final-campus)
endif()

# 压缩器仅在构建时执行。打包工具使用 std::filesystem，运行程序保持 C++11。
add_library(campus-storage STATIC runtime/CampusArchive.cpp runtime/CampusCodec.c)
add_executable(campus-pack pack/PackCampus.cpp)
set_target_properties(campus-pack PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/pack-tools")
target_link_libraries(campus-pack PRIVATE campus-storage)

add_executable(${campus_target} main.cpp InitShader.cpp runtime/CampusFiles.cpp runtime/CampusGeometry.cpp)
target_include_directories(${campus_target} PRIVATE include .)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # 保留 F5 的调试符号与断点，避免大批矩阵运算在 -O0 下展开为大量临时调用。
    target_compile_options(${campus_target} PRIVATE $<$<CONFIG:Debug>:-Og>)
endif()
target_link_libraries(${campus_target} PRIVATE campus-storage glad::glad glfw glm::glm)

set(runtime_dir "${CMAKE_CURRENT_BINARY_DIR}")
if(campus_target STREQUAL "final-campus")
    set(runtime_dir "${CMAKE_BINARY_DIR}/bin/final-campus")
    set_target_properties(${campus_target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${runtime_dir}")
endif()
foreach(target IN ITEMS ${campus_target} campus-storage)
    set_target_properties(${target} PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
endforeach()
foreach(target IN ITEMS ${campus_target} campus-pack campus-storage)
    if(MSVC)
        target_compile_options(${target} PRIVATE /utf-8)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        target_compile_options(${target} PRIVATE -finput-charset=UTF-8 -fexec-charset=UTF-8)
    endif()
    if(MINGW AND NOT target STREQUAL "campus-storage")
        target_link_options(${target} PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
endforeach()
if(MINGW)
    target_link_options(campus-pack PRIVATE -municode -s)
    # 发布版只保留运行所需的内容。F5 构建仍保留源码与断点符号。
    target_link_options(${campus_target} PRIVATE $<$<CONFIG:Release>:-s>)
endif()
# 第三方编解码和离线打包是热点，即使使用 F5，仍以优化方式编译。
foreach(target IN ITEMS campus-pack campus-storage)
    if(MSVC)
        target_compile_options(${target} PRIVATE /O2 /Ob2 /RTC-)
    else()
        target_compile_options(${target} PRIVATE -O3)
    endif()
endforeach()

# 将新增、移除和修改资产都作为增量依赖。着色器单独更新，不触发网格重压或链接。
file(GLOB_RECURSE campus_files CONFIGURE_DEPENDS LIST_DIRECTORIES false "${CMAKE_CURRENT_SOURCE_DIR}/assets/*")
set(pack_dir "${runtime_dir}/assets")
if(CMAKE_CONFIGURATION_TYPES)
    set(pack_dir "${runtime_dir}/${CMAKE_CFG_INTDIR}/assets")
endif()
set(pack_file "${pack_dir}/campus.szp")
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/campus-sources.txt" CONTENT "${campus_files}")
add_custom_command(OUTPUT "${pack_file}"
    COMMAND campus-pack "${CMAKE_CURRENT_SOURCE_DIR}/assets" "${pack_file}"
    DEPENDS campus-pack ${campus_files} "${CMAKE_CURRENT_BINARY_DIR}/campus-sources.txt"
    COMMENT "Packing campus resources" VERBATIM)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/stage-campus-$<CONFIG>.cmake"
    CONTENT "file(COPY [[${CMAKE_CURRENT_SOURCE_DIR}/shaders]] DESTINATION [[$<TARGET_FILE_DIR:${campus_target}>]])\nfile(COPY [[${CMAKE_CURRENT_SOURCE_DIR}/assets/CREDITS.txt]] [[${CMAKE_CURRENT_SOURCE_DIR}/vendor/zstd/LICENSE]] DESTINATION [[$<TARGET_FILE_DIR:${campus_target}>/assets]])\n")
add_custom_target(campus-resources DEPENDS "${pack_file}"
    COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_BINARY_DIR}/stage-campus-$<CONFIG>.cmake"
    COMMENT "Updating campus shaders and credits" VERBATIM)
add_dependencies(${campus_target} campus-resources)
add_test(NAME final-campus-zhili COMMAND ${campus_target} --zhili-check
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:${campus_target}>")
add_test(NAME final-campus-motion COMMAND ${campus_target} --motion-check
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:${campus_target}>")
add_test(NAME final-campus-pack COMMAND ${campus_target} --pack-check
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:${campus_target}>")
add_test(NAME final-campus-wenshan COMMAND ${campus_target} --wenshan-check
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:${campus_target}>")
add_test(NAME final-campus-streets COMMAND ${campus_target} --streets-check
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:${campus_target}>")
add_test(NAME final-campus-lighting COMMAND ${campus_target} --lighting-check
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:${campus_target}>")
add_test(NAME final-campus-map COMMAND ${campus_target} --map-check
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:${campus_target}>")
add_test(NAME final-campus-roads COMMAND ${campus_target} --interior-roads-check
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:${campus_target}>")
add_test(NAME final-campus-landscape COMMAND ${campus_target} --landscape-walk-check
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:${campus_target}>")
add_test(NAME final-campus-logic COMMAND ${campus_target} --self-test
    WORKING_DIRECTORY "$<TARGET_FILE_DIR:${campus_target}>")
