#Profiling: cached vs uncached generate
import torch
import statistics
import time
from src.utils import set_seed
from src.model import TinyLM
from src.tokenizer import CharTokenizer
from src.data import load_stories, split_stories
from config import Config

cfg = Config()
device = "cuda" if torch.cuda.is_available() else "cpu"
print(device)
set_seed(cfg.seed)
data = load_stories(cfg.data_slice)
train_stories, val_stories = split_stories(data, cfg.val_fraction, cfg.seed)
tok = CharTokenizer(train_stories)

model = TinyLM(tok.vocab_size, cfg.n_embd, cfg.n_heads, cfg.n_layer, cfg.block_size, cfg.scale_attn)
state = torch.load("/content/mydrive/MyDrive/runs/final_emb128_layers6_lr6e-3_5k_blocksize256/model.pt", map_location=device)
model.load_state_dict(state)
model.to(device)
model.eval()

def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def time_generate(gen_fn, x, n_new, warmup=1, repeats=3):
    timing = []
    with torch.no_grad():
        for _ in range(warmup):
            torch.manual_seed(0)
            gen_fn(x, n_new)
        for _ in range(repeats):
            torch.manual_seed(0)
            sync()
            start = time.perf_counter()
            gen_fn(x, n_new)
            sync()
            end = time.perf_counter()
            timing.append((end - start) * 1000)
    return statistics.median(timing)

x = torch.tensor([tok.encode("Once upon a time")], dtype=torch.long).to(device)

results = []
for n_new in [50, 100, 200, 240]:      # 16 + 240 = 256, the block_size limit
    t_uncached = time_generate(model.generate, x, n_new)
    t_cached = time_generate(model.generate_cached, x, n_new)
    speedup = t_uncached / t_cached
    results.append([n_new, t_uncached, t_cached, speedup])
    print(f"n={n_new}: uncached {t_uncached:.0f} ms, cached {t_cached:.0f} ms, speedup {speedup:.2f}x")
