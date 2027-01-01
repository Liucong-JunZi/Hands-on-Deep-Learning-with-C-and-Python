#pragma once
float launch_smem_tree_reduce(const float* h_in, float* h_out, int n);
float launch_warp_shfl_reduce(const float* h_in, float* h_out, int n);
