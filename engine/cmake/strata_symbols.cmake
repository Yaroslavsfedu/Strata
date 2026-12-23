# STRATA_KEEP_SYMBOLS: compile the HOST code with debug information so the release scripts can keep a symbol file
# (.debug) for every engine they ship.  The symbol files are never part of a package or a release asset
# (tools/packaging/keep_symbols.py, docs/RELEASING.md); they are what turns a crash address back into a source line.
#
# The generated code does not change: debug information is a separate section, and no flag here lowers an
# optimisation level or defines a macro.  Device code never gets debug flags (nvcc -G turns optimisations off);
# only the host side of a .cu file does.  tools/packaging/keep_symbols.py check compares the code sections
# (.text, .nv_fatbin on ELF) of a build made with and without it.
#   gcc and clang: -g on C/C++ files and on nvcc's host compiler (-Xcompiler -g).  Each is shown with a
#   same-build-directory control (tools/packaging/keep_symbols.py check) by the release scripts' owners.
include_guard(GLOBAL)
option(STRATA_KEEP_SYMBOLS "compile host code with debug information so a symbol file can be kept per release build (same machine code)" OFF)
if(STRATA_KEEP_SYMBOLS)
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX,OBJCXX>:-g>" "$<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler -g>")
  message(STATUS "STRATA_KEEP_SYMBOLS: host debug information on (the code does not change)")
endif()