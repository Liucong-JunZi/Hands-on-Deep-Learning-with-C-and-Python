#pragma once
float launch_conv1d_naive(const float* h_in, const float* h_w, float* h_out, int n);
float launch_conv1d_smem(const float* h_in, const float* h_w, float* h_out, int n);
float launch_conv1d_smem_cpu_head(const float* h_in, const float* h_w, float* h_out, int n);
