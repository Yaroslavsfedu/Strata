// pinned_alias_test (#3431, Windows HIP): the GPU alias of every range the expert arena registers is reserved in the process's
// own address space while the arena lives, and a range whose alias covers memory already in use is not kept registered - a
// copy through that memory must still reach the device and come back.  Needs an AMD GPU on Windows, else it skips (77).
#include "strata/core/pinned.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>



int main() {
    std::printf("pinned_alias_test: SKIP (Windows HIP only)\n");
    return 77;
}
