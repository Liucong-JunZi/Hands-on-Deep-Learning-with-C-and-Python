#include "reduce.h"

#include <cmath>
#include <cstdio>
#include <vector>

static double cpu_reduce_double(const std::vector<float>& x) {
    double acc = 0.0;
    for (float v : x) acc += static_cast<double>(v);
    return acc;
}

static void check_one(const char* name, float (*fn)(const float*, float*, int),
                      const std::vector<float>& h_in, double ref) {
    float out = 0.0f;
    float gbps = fn(h_in.data(), &out, static_cast<int>(h_in.size()));
    double rel_err = std::fabs(static_cast<double>(out) - ref) / (std::fabs(ref) + 1e-12);
    const char* tag = (rel_err < 1e-4) ? "PASS" : "FAIL";
    std::printf("[%s] %-22s N=%-9zu out=%.2f ref=%.2f rel_err=%.2e (%.2f GB/s)\n",
                tag, name, h_in.size(), out, ref, rel_err, gbps);
}

int main() {
    const std::vector<int> sizes = {1, 255, 256, 257, 1 << 24};

    for (int n : sizes) {
        std::vector<float> h_in(n);
        for (int i = 0; i < n; ++i) {
            h_in[i] = static_cast<float>((i % 13) + 1) * 0.25f;
        }
        double ref = cpu_reduce_double(h_in);
        std::printf("--- N = %d ---\n", n);
        check_one("reduce_v1_divergent", launch_reduce_v1_divergent, h_in, ref);
        check_one("reduce_v2_sequential", launch_reduce_v2_sequential, h_in, ref);
        check_one("reduce_v3_first_add", launch_reduce_v3_first_add, h_in, ref);
    }
    return 0;
}
