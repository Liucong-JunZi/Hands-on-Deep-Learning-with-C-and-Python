#include "engine.h"
#include <cstdio>

int main() {
    const int rows = 32;
    const int hidden_size = 2048;
    const int repeats = 200;

    EngineReport r = run_mini_kv_engine(rows, hidden_size, repeats);
    printf("=== mini-kv-engine API Walkthrough ===\n");
    printf("SMs: %d | Recommended block: %d\n", r.sm_count, r.recommended_block);
    printf("Eager step: %.4f ms | CUDA Graph step: %.4f ms | Speedup: %.2fx\n",
           r.eager_ms, r.graph_ms, r.eager_ms / r.graph_ms);
    printf("[%s] Eager vs Graph max_diff = %.6e | atomicMin=%d | atomicCAS=%d\n",
           (r.max_diff < 1e-5f ? "PASS" : "FAIL"), r.max_diff, r.global_min_bucket, r.cas_flag);
    return 0;
}
