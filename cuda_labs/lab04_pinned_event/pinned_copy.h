#pragma once
#include <cstddef>
void bench_h2d_d2h(size_t bytes, bool pinned, float* h2d_gbs, float* d2h_gbs);
