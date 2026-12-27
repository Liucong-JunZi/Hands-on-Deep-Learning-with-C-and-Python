#pragma once
float launch_vec_add_1to1(const float* h_a, const float* h_b, float* h_c, int n);
float launch_vec_add_stride(const float* h_a, const float* h_b, float* h_c, int n, int grid_mult);
