#include "indexing.h"
#include <vector>
#include <cstdio> 
#include <cmath> 
#include <utility>
int main(){
    for( int n: {1, 256, 257,1000003}){
        std::vector<float> h_a(n),h_b(n,0.0f);
        
        float a=1.2f,b=3.3f;

        for(int i = 0 ;i< n;i++){
            h_a[i]=sinf(static_cast<float>(i));
        }
        launch_axpy_1d(h_a.data(), h_b.data(),a,b, n);
        float max_diff = 0.0f;
        for (int i = 0; i < n; ++i) {
            float ref =a * h_a[i] + b;
            max_diff = fmaxf(max_diff, fabsf(h_b[i] - ref));
        }
        printf("[%s] N=%-8d max_diff=%.6e\n",
               (max_diff == 0.0f ? "PASS" : "FAIL"), n, max_diff);
        
    
    }
    for(auto [rows,cols] : {std::pair{1,1},{503, 777}, {4096, 4096}}){
        int n = rows * cols;
        std::vector<float> h_a(n),h_b(n),h_c(n,0.0f);
        for(int i = 0 ;i< n;i++){
            h_a[i]=sinf(static_cast<float>(i));
            h_b[i] = -0.5f * static_cast<float>(i % 13);
        }
        launch_mat_add_2d(h_a.data(), h_b.data(), h_c.data(),rows,cols,true);
        float max_diff = 0.0f;
        for (int i = 0; i < n; ++i) {
            float ref = h_a[i] + h_b[i];
            max_diff = fmaxf(max_diff, fabsf(h_c[i] - ref));
        }
        printf("[%s] N=%-8d max_diff=%.6e\n",
               (max_diff == 0.0f ? "PASS" : "FAIL"), n, max_diff);
    
    }

    return 0;
}
