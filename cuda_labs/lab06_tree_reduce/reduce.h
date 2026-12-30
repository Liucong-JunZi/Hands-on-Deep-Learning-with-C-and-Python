#pragma once
float launch_reduce_v1_divergent(const float* h_in, float* h_out, int n);
float launch_reduce_v2_sequential(const float* h_in, float* h_out, int n);
float launch_reduce_v3_first_add(const float* h_in, float* h_out, int n);
