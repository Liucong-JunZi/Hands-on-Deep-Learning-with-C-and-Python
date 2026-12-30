#include "conv1d.h"
#include <vector>
#include <cstdio> 
#include <cmath> 
#include <utility>

int main(){
    float ms1 = 0.0f;
    float ms2 =0.0f;
    int n = 1024;
    std::vector<float> h_in(n),h_w(7),h_out(n,0.0f);
        for(int i = 0 ;i< n;i++){
            h_in[i]=sinf(static_cast<float>(i));
            
        }
        for(int i = 0; i < 7;i++){
            h_w[i] = -0.5f * static_cast<float>(i % 13);
        }
    ms1 = launch_conv1d_naive(h_in.data(),h_w.data(),h_out.data(),n);
    ms2 = launch_conv1d_smem(h_in.data(),h_w.data(),h_out.data(),n);
    printf("不使用共享内存:%fms,使用共享内存%fms",ms1,ms2);
}