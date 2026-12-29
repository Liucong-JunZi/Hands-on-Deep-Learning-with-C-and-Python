#include "pinned_copy.h"
#include <vector>
#include <cstdio> 
#include <cmath> 

int main(){
    float h2d_gbs = 0.0f;
    float d2h_gbs =0.0f;

    bench_h2d_d2h(102400000,true,&h2d_gbs,&d2h_gbs);
    printf("带锁的内存带宽:h2d_gbs:%fGB/s,d2h_gbs:%fGB/s",h2d_gbs,d2h_gbs);

    bench_h2d_d2h(102400000,false,&h2d_gbs,&d2h_gbs);
    printf("不带锁的内存带宽:h2d_gbs:%fGB/s,d2h_gbs:%fGB/s",h2d_gbs,d2h_gbs);

}