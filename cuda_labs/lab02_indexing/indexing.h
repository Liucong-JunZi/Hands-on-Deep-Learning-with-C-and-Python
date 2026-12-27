#pragma once
void launch_axpy_1d(const float* h_x, float* h_y, float a, float b, int n);
void launch_mat_add_2d(const float* h_a, const float* h_b, float* h_c, int rows, int cols, bool col_is_x = true);
