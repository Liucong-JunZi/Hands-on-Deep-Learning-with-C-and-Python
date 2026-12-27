#include "vec_add.h"
#include <vector>
#include <cstdio> 
#include <cmath> 
int main(){

    for(int n : {1, 256, 257,1000003}){
        std::vector<float> h_a(n),h_b(n),h_c(n,0.0f);
        for(int i = 0 ;i< n;i++){
            h_a[i]=sinf(static_cast<float>(i));
            h_b[i] = -0.5f * static_cast<float>(i % 13);
        }
        launch_vec_add(h_a.data(), h_b.data(), h_c.data(), n);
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
