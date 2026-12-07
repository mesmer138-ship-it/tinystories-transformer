#Profiling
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
device = "cpu"#torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
set_seed(cfg.seed)
data = load_stories(cfg.data_slice)
train_stories,val_stories = split_stories(data,cfg.val_fraction,cfg.seed)
tok = CharTokenizer(train_stories)
train_ids = encode_stories(train_stories,tok)
val_ids =  encode_stories(val_stories,tok)
model = TinyLM(tok.vocab_size,cfg.n_embd,cfg.n_heads,cfg.n_layer,cfg.block_size,cfg.scale_attn)
state = torch.load("/content/mydrive/MyDrive/runs/final_emb128_layers6_lr6e-3_5k_blocksize256/model.pt", map_location=device)
model.load_state_dict(state)
model.to(device)
model.eval()
#x = "Once Upon a time"

def time_forward(model,x,y):
    timing = []
    with torch.no_grad():
     logits = model(x)
     for _ in range(10):
      torch.cuda.synchronize()
      start = time.perf_counter()
      logits = model.generate_cached(x,y)
      torch.cuda.synchronize()
      end = time.perf_counter()
      timing.append((end-start)*1000)
    return(statistics.median(timing))


chars = [100,200,300,400]
length_time = []
for y in chars:
  #x =  torch.randint(1,tok.vocab_size,(1,y))
  x = "Once Upon a time"
  x = tok.encode(x)
  x = torch.tensor([x],dtype=torch.long)
  x= x.to(device)
  duration = time_forward(model,x,y)
  length_time.append([y,duration])
  print(y,duration)





