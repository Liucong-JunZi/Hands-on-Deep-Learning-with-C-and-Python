import torch
from torch.profiler import profile, ProfilerActivity, schedule

activities = [ProfilerActivity.CPU]
if torch.cuda.is_available():
    activities.append(ProfilerActivity.CUDA)

device = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(1024, 1024, device=device)
y = torch.randn(1024, 1024, device=device)

with profile(
    activities=activities,
    schedule=schedule(wait=1, warmup=1, active=3, repeat=1),
    on_trace_ready=lambda p: p.export_chrome_trace("trace.json"),
    record_shapes=True,
    profile_memory=True,
) as prof:
    for step in range(5):
        z = x @ y
        z = torch.relu(z)
        prof.step()

print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
