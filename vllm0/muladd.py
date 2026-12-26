import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity, schedule
data = torch.load('data/glove-wiki-gigaword-50/glove_50d.pt',weights_only=True)

vectors = data["vectors"] 
words = data["words"] 
word2idx = data["word2idx"]
device = 'cuda'
vectors = vectors.to(device)
def f1(vectors, words, word2idx, pos1="king", neg="man", pos2="woman", k=5):
    normed = F.normalize(vectors, p=2, dim=1)
    query = normed[word2idx[pos1]] - normed[word2idx[neg]] + normed[word2idx[pos2]]
    scores = normed @ query
    vals, idxs = torch.topk(scores, k=k)
    for v, i in zip(vals, idxs):
        print(f"{words[i.item()]:12s} {v.item():.4f}")

with profile(
    activities=[ProfilerActivity.CUDA,ProfilerActivity.CPU],
    schedule=schedule(wait=1, warmup=1, active=3, repeat=1),
    on_trace_ready=lambda p: p.export_chrome_trace("trace.json"),
    record_shapes=True,
    profile_memory=True,
) as prof:
    for step in range(5):
        f1(vectors, words,word2idx)
        prof.step()
# the profiler table
prof.key_averages().table(sort_by="cuda_time_total", row_limit=15)
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))