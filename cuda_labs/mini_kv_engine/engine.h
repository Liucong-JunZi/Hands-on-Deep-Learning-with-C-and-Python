#pragma once

struct EngineReport {
    int sm_count = 0;
    int recommended_block = 0;
    float eager_ms = 0.0f;
    float graph_ms = 0.0f;
    float max_diff = 0.0f;
    int global_min_bucket = 0;
    int cas_flag = 0;
};

// 一次运行完整 7 阶段：体检 → 显存池 → 拷贝 → 流并发+Kernel原语 → Event计时 → CUDA Graph → 进阶API演示
EngineReport run_mini_kv_engine(int rows, int hidden_size, int repeats);
