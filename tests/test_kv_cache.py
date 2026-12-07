#kv cache
import torch
import statistics
import time
from torch.utils.tensorboard import SummaryWriter
from src.utils import set_seed, get_lr
from src.model import TinyLM
from src.tokenizer import CharTokenizer
from src.data import load_stories, split_stories, encode_stories, get_batch
from config import Config
cfg = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
set_seed(cfg.seed)
data = load_stories(cfg.data_slice)
train_stories,val_stories = split_stories(data,cfg.val_fraction,cfg.seed)
tok = CharTokenizer(train_stories)
model = TinyLM(tok.vocab_size, cfg.n_embd, cfg.n_heads, cfg.n_layer, cfg.block_size, cfg.scale_attn)
state = torch.load("/content/mydrive/MyDrive/runs/final_emb128_layers6_lr6e-3_5k_blocksize256/model.pt", map_location=device)
model.load_state_dict(state)
model.to(device)
model.eval()

# Prompt: (1, 16)
x = torch.tensor([tok.encode("Once upon a time")], dtype=torch.long).to(device)

# Uncached
torch.manual_seed(0)
a = model.generate(x, 200)

# Cached, same seed
torch.manual_seed(0)
b = model.generate_cached(x, 200)

print("identical:", torch.equal(a, b))
print(tok.decode(b[0].tolist()))

