cmake_minimum_required(VERSION 3.20)
project(quesel_ocr LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(QUESEL_OCR_ANDROID "Build for Android with the opencv-mobile static libs" OFF)
set(QUESEL_OCR_OCV_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/opencv-mobile/sdk/native"
    CACHE PATH "opencv-mobile sdk/native directory")

find_package(Threads REQUIRED)
find_package(ncnn REQUIRED)

if(QUESEL_OCR_ANDROID)
    set(_quesel_ocr_mnn_default "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/mnn-android-v80")
else()
    set(_quesel_ocr_mnn_default "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/mnn-host")
endif()
set(QUESEL_OCR_MNN_ROOT "${_quesel_ocr_mnn_default}" CACHE PATH "MNN install root (include/MNN, lib/libMNN.a)")
if(EXISTS "${QUESEL_OCR_MNN_ROOT}/lib/libMNN.a" AND EXISTS "${QUESEL_OCR_MNN_ROOT}/include/MNN/Interpreter.hpp")
    set(_quesel_ocr_mnn_found ON)
else()
    set(_quesel_ocr_mnn_found OFF)
endif()
option(QUESEL_OCR_MNN "Use the optional MNN detector backend (default ON when MNN is found)" ${_quesel_ocr_mnn_found})
option(QUESEL_OCR_TESS "Use the optional Tesseract LSTM reader backend (tess.txt in a reader dir)" OFF)
if(QUESEL_OCR_ANDROID)
    set(_quesel_ocr_tess_default "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/tess-android")
else()
    set(_quesel_ocr_tess_default "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/tess-host")
endif()
set(QUESEL_OCR_TESS_ROOT "${_quesel_ocr_tess_default}" CACHE PATH "Tesseract/Leptonica install root")
if(QUESEL_OCR_TESS AND (NOT EXISTS "${QUESEL_OCR_TESS_ROOT}/lib/libtesseract.a" OR
                   NOT EXISTS "${QUESEL_OCR_TESS_ROOT}/lib/libleptonica.a" OR
                   NOT EXISTS "${QUESEL_OCR_TESS_ROOT}/include/tesseract/baseapi.h"))
    message(FATAL_ERROR "QUESEL_OCR_TESS=ON but no Tesseract install at ${QUESEL_OCR_TESS_ROOT} "
                        "(run scripts/build_tess.sh, or set QUESEL_OCR_TESS_ROOT / -DQUESEL_OCR_TESS=OFF)")
endif()
if(QUESEL_OCR_MNN AND (NOT EXISTS "${QUESEL_OCR_MNN_ROOT}/lib/libMNN.a" OR NOT EXISTS "${QUESEL_OCR_MNN_ROOT}/include/MNN/Interpreter.hpp"))
    message(FATAL_ERROR "QUESEL_OCR_MNN=ON but no MNN install at ${QUESEL_OCR_MNN_ROOT} (set QUESEL_OCR_MNN_ROOT or -DQUESEL_OCR_MNN=OFF)")
endif()

set(QUESEL_OCR_SOURCES
    src/util.cpp
    src/config.cpp
    src/cpu_layout.cpp
    src/options.cpp
    src/detector.cpp
    src/curved.cpp
    src/recognizer.cpp
    src/script_cls.cpp
    src/orient_cls.cpp
    src/ctc_align.cpp
    src/ar_space.cpp
    src/ar_lexicon.cpp
    src/lang_route.cpp
    src/keep_rule.cpp
    src/missed_text.cpp
    src/reading_order.cpp
    src/side_text.cpp
    src/span_reread.cpp
    src/word_space.cpp
    src/number_merge.cpp
    src/ar_crop.cpp
    src/restack.cpp
    src/lineseg.cpp
    src/pipeline.cpp
    src/page_detect.cpp
    src/page_chains.cpp
    src/page_rescue.cpp
    src/page_scripts.cpp
    src/page_side.cpp
    src/page_output.cpp
    src/line_text.cpp
    src/screen_layout.cpp
    src/line_crop.cpp
    src/line_rules.cpp
    src/jsonl.cpp
    src/rec_lines.cpp
    src/probe.cpp
    src/perf_hint.cpp)

add_library(quesel_ocr STATIC ${QUESEL_OCR_SOURCES})
target_include_directories(quesel_ocr PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(quesel_ocr PUBLIC ncnn Threads::Threads)
if(QUESEL_OCR_MNN)
    target_include_directories(quesel_ocr PUBLIC "${QUESEL_OCR_MNN_ROOT}/include")
    target_compile_definitions(quesel_ocr PUBLIC QUESEL_OCR_MNN=1)
    target_link_libraries(quesel_ocr PUBLIC "${QUESEL_OCR_MNN_ROOT}/lib/libMNN.a")
    if(QUESEL_OCR_ANDROID)
        target_link_libraries(quesel_ocr PUBLIC log android)
    endif()
endif()
if(QUESEL_OCR_TESS)
    target_include_directories(quesel_ocr PUBLIC "${QUESEL_OCR_TESS_ROOT}/include")
    target_compile_definitions(quesel_ocr PUBLIC QUESEL_OCR_TESS=1)
    target_link_libraries(quesel_ocr PUBLIC
        "${QUESEL_OCR_TESS_ROOT}/lib/libtesseract.a"
        "${QUESEL_OCR_TESS_ROOT}/lib/libleptonica.a")
    if(QUESEL_OCR_ANDROID)
        target_link_libraries(quesel_ocr PUBLIC log)
    else()
        target_link_libraries(quesel_ocr PUBLIC ${CMAKE_DL_LIBS} m)
    endif()
endif()

if(QUESEL_OCR_ANDROID)
    if(NOT ANDROID_ABI)
        set(ANDROID_ABI arm64-v8a)
    endif()
    # opencv-mobile ships a properly exported CMake package per ABI (including
    # the Arm KleidiCV static libs that libopencv_core depends on).
    set(ANDROID_NDK_ABI_NAME "${ANDROID_ABI}")
    set(OpenCV_DIR "${QUESEL_OCR_OCV_ROOT}/jni")
    find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)
    target_include_directories(quesel_ocr PUBLIC "${QUESEL_OCR_OCV_ROOT}/jni/include")
    target_link_libraries(quesel_ocr PUBLIC ${OpenCV_LIBS})
    target_compile_definitions(quesel_ocr PUBLIC QUESEL_OCR_ANDROID=1)
    target_link_libraries(quesel_ocr PUBLIC dl)  # perf_hint.cpp looks its functions up
    add_compile_options(-O3 -fopenmp)
    # add_compile_options reaches only targets declared after it, so the quesel_ocr library itself
    # builds without -fopenmp (ncnn brings its own OpenMP). perf_hint.cpp needs it to find the
    # detector's OpenMP threads for the performance hint session.
    set_source_files_properties(src/perf_hint.cpp PROPERTIES COMPILE_OPTIONS "-fopenmp")
    option(QUESEL_OCR_STRIP "strip the Android executable" ON)
    add_link_options(-fopenmp -static-openmp)
    if(QUESEL_OCR_STRIP)
        add_link_options(-s)
    endif()
else()
    find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
    target_include_directories(quesel_ocr PUBLIC ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(quesel_ocr PUBLIC ${OpenCV_LIBS} dl m)
endif()

add_executable(quesel_ocr_cli src/cli.cpp)
target_link_libraries(quesel_ocr_cli PRIVATE quesel_ocr)

# Also built for Android: only arm64 shows the read past the image it guards against.
add_executable(test_resize_guard tests/test_resize_guard.cpp)
target_link_libraries(test_resize_guard PRIVATE quesel_ocr)
target_include_directories(test_resize_guard PRIVATE src)

if(NOT QUESEL_OCR_ANDROID)
    enable_testing()
    add_executable(test_ctc_align tests/test_ctc_align.cpp)
    target_link_libraries(test_ctc_align PRIVATE quesel_ocr)
    target_include_directories(test_ctc_align PRIVATE src)
    add_test(NAME ctc_align COMMAND test_ctc_align)
    add_executable(test_options tests/test_options.cpp)
    target_link_libraries(test_options PRIVATE quesel_ocr)
    target_include_directories(test_options PRIVATE src)
    add_test(NAME options COMMAND test_options)
    add_executable(test_ar_space tests/test_ar_space.cpp)
    target_link_libraries(test_ar_space PRIVATE quesel_ocr)
    target_include_directories(test_ar_space PRIVATE src)
    add_test(NAME ar_space COMMAND test_ar_space)
    add_executable(test_bounded_pool tests/test_bounded_pool.cpp)
    target_link_libraries(test_bounded_pool PRIVATE quesel_ocr)
    target_include_directories(test_bounded_pool PRIVATE src)
    add_test(NAME bounded_pool COMMAND test_bounded_pool)
    add_executable(test_collapse_map tests/test_collapse_map.cpp)
    target_include_directories(test_collapse_map PRIVATE src)
    add_test(NAME collapse_map COMMAND test_collapse_map)
    add_executable(test_rtl_text tests/test_rtl_text.cpp src/util.cpp)
    target_include_directories(test_rtl_text PRIVATE src include)
    add_test(NAME rtl_text COMMAND test_rtl_text)
    add_executable(test_lang_route tests/test_lang_route.cpp)
    target_link_libraries(test_lang_route PRIVATE quesel_ocr)
    target_include_directories(test_lang_route PRIVATE src)
    add_test(NAME lang_route COMMAND test_lang_route)
    add_executable(test_word_space tests/test_word_space.cpp)
    target_link_libraries(test_word_space PRIVATE quesel_ocr)
    target_include_directories(test_word_space PRIVATE src)
    add_test(NAME word_space COMMAND test_word_space)
    add_executable(test_missed_text tests/test_missed_text.cpp)
    target_link_libraries(test_missed_text PRIVATE quesel_ocr)
    target_include_directories(test_missed_text PRIVATE src)
    add_test(NAME missed_text COMMAND test_missed_text)
    add_executable(test_side_text tests/test_side_text.cpp)
    target_link_libraries(test_side_text PRIVATE quesel_ocr)
    target_include_directories(test_side_text PRIVATE src)
    add_test(NAME side_text COMMAND test_side_text)
    add_executable(test_reading_order tests/test_reading_order.cpp)
    target_link_libraries(test_reading_order PRIVATE quesel_ocr)
    target_include_directories(test_reading_order PRIVATE src)
    add_test(NAME reading_order COMMAND test_reading_order)
    add_executable(test_span_reread tests/test_span_reread.cpp)
    target_link_libraries(test_span_reread PRIVATE quesel_ocr)
    target_include_directories(test_span_reread PRIVATE src)
    add_test(NAME span_reread COMMAND test_span_reread)
    add_executable(test_keep_rule tests/test_keep_rule.cpp)
    target_link_libraries(test_keep_rule PRIVATE quesel_ocr)
    target_include_directories(test_keep_rule PRIVATE src)
    add_test(NAME keep_rule COMMAND test_keep_rule)
    add_executable(test_number_merge tests/test_number_merge.cpp)
    target_link_libraries(test_number_merge PRIVATE quesel_ocr)
    target_include_directories(test_number_merge PRIVATE src)
    add_test(NAME number_merge COMMAND test_number_merge)
    add_executable(test_line_rules tests/test_line_rules.cpp)
    target_link_libraries(test_line_rules PRIVATE quesel_ocr)
    target_include_directories(test_line_rules PRIVATE src)
    add_test(NAME line_rules COMMAND test_line_rules)
    add_executable(test_lineseg tests/test_lineseg.cpp)
    target_link_libraries(test_lineseg PRIVATE quesel_ocr)
    target_include_directories(test_lineseg PRIVATE src)
    add_test(NAME lineseg COMMAND test_lineseg)
    add_executable(test_restack tests/test_restack.cpp)
    target_link_libraries(test_restack PRIVATE quesel_ocr)
    target_include_directories(test_restack PRIVATE src)
    add_test(NAME restack COMMAND test_restack)
    add_executable(test_ar_crop tests/test_ar_crop.cpp)
    target_link_libraries(test_ar_crop PRIVATE quesel_ocr)
    target_include_directories(test_ar_crop PRIVATE src)
    add_test(NAME ar_crop COMMAND test_ar_crop)
    add_test(NAME resize_guard COMMAND test_resize_guard)
    # Pages in 13 scripts through the whole engine: every line has to reach the reader for its script. Skipped without the models.
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
        set(QUESEL_OCR_MODEL_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../models" CACHE PATH "models for the routing test")
        add_test(NAME routing COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/routing/run.py $<TARGET_FILE:quesel_ocr_cli> ${QUESEL_OCR_MODEL_ROOT})
        add_test(NAME routing_best COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/routing/run.py $<TARGET_FILE:quesel_ocr_cli> ${QUESEL_OCR_MODEL_ROOT} ${CMAKE_CURRENT_SOURCE_DIR}/profiles/best.txt)
        set_tests_properties(routing routing_best PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
endif()
