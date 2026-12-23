cmake_minimum_required(VERSION 3.20)
project(pge_emulator CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(SystemCLanguage CONFIG REQUIRED)

# Header-only platform layer: logging, signal helpers, SystemC, nlohmann/json.
add_library(emu_platform INTERFACE)
target_include_directories(emu_platform INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
target_compile_features(emu_platform INTERFACE cxx_std_17)
target_link_libraries(emu_platform INTERFACE SystemC::systemc)

# Generic memory components (lib/) + the PGE blocks, one static lib.
file(GLOB PGE_SRC CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/src/lib/*.cpp
     ${CMAKE_CURRENT_SOURCE_DIR}/src/pge/*.cpp
     ${CMAKE_CURRENT_SOURCE_DIR}/src/pge/rref/*.cpp)
add_library(emu_pge STATIC ${PGE_SRC})
target_link_libraries(emu_pge PUBLIC emu_platform)

enable_testing()
set(VERIF ${CMAKE_CURRENT_SOURCE_DIR}/../verification/pge)
set(TABLES ${VERIF}/tables)
set(GROW ${VERIF}/grow_vectors)

# add_unit_test(<name>)  -> tests/<path>.cpp, registered as ctest <name>
function(add_unit_test name path)
  add_executable(test_${name} tests/${path}.cpp)
  target_link_libraries(test_${name} PRIVATE emu_pge)
  add_test(NAME ${name} COMMAND test_${name})
endfunction()

# --- lib ----------------------------------------------------------------------
add_unit_test(regfile_rom lib/test_regfile_rom)
add_unit_test(regfile_ram lib/test_regfile_ram)
add_unit_test(banked_ram  lib/test_banked_ram)
add_unit_test(sync_rom    lib/test_sync_rom)

# --- PGE: RREF datapath -------------------------------------------------------
add_unit_test(bank_addr_gen       pge/rref/test_bank_addr_gen)
add_unit_test(stage1_merge_extend pge/rref/test_stage1_merge_extend)
add_unit_test(stage2_classify     pge/rref/test_stage2_classify)
add_unit_test(stage3_t_sweep      pge/rref/test_stage3_t_sweep)

add_executable(test_rref_engine tests/pge/rref/test_rref_engine.cpp)
target_link_libraries(test_rref_engine PRIVATE emu_pge)
add_test(NAME rref_engine COMMAND test_rref_engine ${VERIF}/rref/vectors/small_w64)

# --- PGE: grow block ----------------------------------------------------------
add_unit_test(min_tree         pge/test_min_tree)
add_unit_test(bank_candidate   pge/test_bank_candidate)
add_unit_test(exclusion_list   pge/test_exclusion_list)
add_unit_test(boundary_stepper pge/test_boundary_stepper)
add_unit_test(reset_walker     pge/test_reset_walker)
add_unit_test(check_tables     pge/test_check_tables)
add_unit_test(grow_tables      pge/test_grow_tables)
add_unit_test(fault_check      pge/test_fault_check)
add_unit_test(gap_check        pge/test_gap_check)
add_unit_test(rref_input_fifo  pge/test_rref_input_fifo)
add_unit_test(running_min      pge/test_running_min)
add_unit_test(fault_words      pge/test_fault_words)

add_executable(test_scan tests/pge/test_scan.cpp)
target_link_libraries(test_scan PRIVATE emu_pge)
add_test(NAME scan_surface COMMAND test_scan ${TABLES}/pge_b16_m4_q16__surface_d5r5p0.001)
add_test(NAME scan_bb      COMMAND test_scan ${TABLES}/pge_b16_m4_q16__bb_n72d6r6p0.001)

# Grow and the PGE top against the golden-model vectors: <table set> <grow vectors>
add_executable(test_grow tests/pge/test_grow.cpp)
target_link_libraries(test_grow PRIVATE emu_pge)
add_executable(test_pge tests/pge/test_pge.cpp)
target_link_libraries(test_pge PRIVATE emu_pge)

function(add_vector_tests suffix tables vectors)
  add_test(NAME grow_${suffix} COMMAND test_grow ${TABLES}/${tables} ${GROW}/${vectors})
  add_test(NAME pge_${suffix}  COMMAND test_pge  ${TABLES}/${tables} ${GROW}/${vectors})
endfunction()

add_vector_tests(surface      pge_b16_m4_q16__surface_d5r5p0.001     surface_r6)
add_vector_tests(surface_bps1 pge_b16_m4_q16__surface_d5r5p0.001     surface_r6_bps1)
add_vector_tests(surface_d3   pge_b16_m4_q16__surface_d3r3p0.001     surface_d3_og40)
add_vector_tests(bb           pge_b16_m4_q16__bb_n72d6r6p0.001          bb_r7)
add_vector_tests(cultivation  pge_b16_m4_q16__cultivation_d3d9p0.001 cultivation_d3d9)

# --- PGE batch run: <table set> <shot stream> at an arrival schedule (tools/) -
set(STREAMS ${VERIF}/streams)
add_executable(pge_batch tools/pge_batch.cpp)
target_link_libraries(pge_batch PRIVATE emu_pge)
add_test(NAME pge_batch_surface_d3
         COMMAND pge_batch ${TABLES}/pge_b16_m4_q16__surface_d3r3p0.001 ${STREAMS}/surface_d3_og40
                 --out ${CMAKE_BINARY_DIR}/pge_batch_surface_d3 --period 20 --strict)
