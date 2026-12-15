
cmake_minimum_required(VERSION 3.20)
project(labs VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

add_library(core STATIC
    src/dataset.cpp
    src/matrix.cpp
    src/matrix_slice.cpp
    src/decision_stump.cpp
    src/split_finder.cpp
    src/cart_tree.cpp
    src/cart_classifier.cpp
    src/cart_regressor.cpp
    src/random_forest_regressor.cpp
    src/random_forest_classifier.cpp
    src/dataset_schema.cpp
    src/data_split.cpp
    src/preprocessor.cpp
    src/metrics.cpp
    src/model_factory.cpp
    src/model_config.cpp
    src/validation.cpp
    src/search.cpp
    src/evaluation.cpp
    src/feature_importance.cpp
    src/activation.cpp
    src/dense_layer.cpp
    src/rmsprop.cpp 
    src/mlp_regressor.cpp
)

target_include_directories(core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

target_compile_options(core PRIVATE -Wall -Wextra)
target_link_libraries(core PUBLIC Threads::Threads)

# Лабораторная №1
add_executable(app
    src/main.cpp
)

target_link_libraries(app PRIVATE core)
target_compile_options(app PRIVATE -Wall -Wextra)
target_include_directories(app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

# Лабораторная №2
foreach(target lab2 lab2_gini lab2_variance)
    add_executable(${target} src/lab2_main.cpp)
    target_link_libraries(${target} PRIVATE core)
    target_compile_options(${target} PRIVATE -Wall -Wextra)
endforeach()

target_compile_definitions(lab2_variance PRIVATE LAB2_VARIANCE)

# Лабораторная №3
add_executable(lab3 src/lab3_main.cpp)
target_link_libraries(lab3 PRIVATE core)
target_compile_options(lab3 PRIVATE -Wall -Wextra)

# Относительный путь data/data.csv разрешается от корня проекта.
add_custom_target(run_lab3
    COMMAND $<TARGET_FILE:lab3>
    DEPENDS lab3
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    USES_TERMINAL
    VERBATIM
)

# Лабораторная №4
add_executable(lab4 src/lab4_main.cpp)
target_link_libraries(lab4 PRIVATE core)
target_compile_options(lab4 PRIVATE -Wall -Wextra)
target_compile_definitions(lab4 PRIVATE LAB4_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
add_custom_target(run_lab4
    COMMAND $<TARGET_FILE:lab4>
    DEPENDS lab4
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    USES_TERMINAL
    VERBATIM
)

# Лабораторная №5
add_executable(prepare_data
    src/prepare_data_main.cpp
)

target_link_libraries(prepare_data PRIVATE core)

target_compile_options(prepare_data PRIVATE -Wall -Wextra)

target_include_directories(prepare_data PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

add_executable(tune_model
    src/tune_model_main.cpp
)

target_link_libraries(tune_model PRIVATE core)

target_include_directories(tune_model PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

target_compile_options(tune_model PRIVATE
    -Wall
    -Wextra
)

add_executable(evaluate_model
    src/evaluate_model_main.cpp
)

target_link_libraries(evaluate_model PRIVATE core)

target_include_directories(evaluate_model PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)

target_compile_options(evaluate_model PRIVATE
    -Wall
    -Wextra
)

# Курсовая
add_executable(coursework src/coursework_main.cpp)
target_link_libraries(coursework PRIVATE core)

# Тесты
add_executable(tests
    tests/tests.cpp
)

target_link_libraries(tests PRIVATE core)
target_compile_options(tests PRIVATE -Wall -Wextra)

add_executable(test_decision_stump tests/test_decision_stump.cpp)
target_link_libraries(test_decision_stump PRIVATE core)
target_compile_options(test_decision_stump PRIVATE -Wall -Wextra)

add_executable(test_cart tests/test_cart.cpp)
target_link_libraries(test_cart PRIVATE core)
target_compile_options(test_cart PRIVATE -Wall -Wextra)

add_executable(test_random_forest tests/test_random_forest.cpp)
target_link_libraries(test_random_forest PRIVATE core)
target_compile_options(test_random_forest PRIVATE -Wall -Wextra)

add_executable(test_lab5 tests/test_lab5.cpp)
target_link_libraries(test_lab5 PRIVATE core)
target_compile_options(test_lab5 PRIVATE -Wall -Wextra)
target_include_directories(test_lab5 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)

add_executable(test_mlp tests/test_mlp.cpp)
target_link_libraries(test_mlp PRIVATE core)
target_compile_options(test_mlp PRIVATE -Wall -Wextra)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tests PRIVATE -UNDEBUG)
    target_compile_options(test_decision_stump PRIVATE -UNDEBUG)
    target_compile_options(test_cart PRIVATE -UNDEBUG)
    target_compile_options(test_random_forest PRIVATE -UNDEBUG)
    target_compile_options(test_lab5 PRIVATE -UNDEBUG)
    target_compile_options(test_mlp PRIVATE -UNDEBUG)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    foreach(target core app lab2 lab2_gini lab2_variance lab3 lab4 tests test_decision_stump test_cart test_random_forest prepare_data tune_model evaluate_model test_lab5 test_mlp coursework)
        target_compile_options(${target} PRIVATE
            -fsanitize=address,undefined
            -fno-omit-frame-pointer
        )
        target_link_options(${target} PRIVATE
            -fsanitize=address,undefined
        )
    endforeach()
endif()

enable_testing()
add_test(NAME unit COMMAND tests)
add_test(NAME decision_stump COMMAND test_decision_stump)
add_test(NAME cart COMMAND test_cart)
add_test(NAME random_forest COMMAND test_random_forest)
add_test(NAME lab5 COMMAND test_lab5)
add_test(NAME mlp COMMAND test_mlp)

# Документация не входит в обычную сборку и не требует Graphviz.
find_package(Doxygen QUIET)
if(DOXYGEN_FOUND)
    configure_file(Doxyfile.in ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile @ONLY)
    add_custom_target(docs
        COMMAND Doxygen::doxygen ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
        COMMENT "Generating HTML documentation with Doxygen"
        VERBATIM
    )
else()
    message(STATUS "Doxygen not found: install it with 'sudo apt install doxygen' to build HTML documentation; app, lab2 and tests remain available.")
    add_custom_target(docs
        COMMAND ${CMAKE_COMMAND} -E echo "Doxygen is required for docs. Install: sudo apt install doxygen. Then configure CMake again."
        COMMAND ${CMAKE_COMMAND} -E false
        VERBATIM
    )
endif()
