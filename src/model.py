import torch
import math

class Head(torch.nn.Module):
  def __init__(self,head_size,block_size,n_embd,scale_attn):
      super().__init__()
      self.query = torch.nn.Linear(n_embd,head_size,bias=False)
      self.key = torch.nn.Linear(n_embd,head_size,bias=False)
      self.value = torch.nn.Linear(n_embd,head_size,bias=False)
      self.head_size = head_size
      mask = torch.ones((block_size,block_size))
      tril = torch.tril(mask)
      self.register_buffer("tril",tril)
      self.scale_attn = scale_attn
    
  def forward(self,x,cache=None):
      q = self.query(x)
      if cache is None:
        k = self.key(x)
        v = self.value(x)
      else:
        past_k, past_v = cache
        k = torch.cat([past_k,self.key(x)],dim=1)
        v = torch.cat([past_v,self.value(x)],dim=1)
   
      scores = q@k.transpose(-1,-2)
      T = x.shape[-2]
      if self.scale_attn:
        pre_mask = scores/math.sqrt(self.head_size) 
      else:
        pre_mask = scores
      self.scores = pre_mask
      if cache is None:
        masked_scores = pre_mask.masked_fill(self.tril[:T,:T]==0,float('-inf'))
        softmax_result = torch.softmax(masked_scores,dim=-1)
      else:
        softmax_result = torch.softmax(pre_mask,dim=-1)
      self.weights = softmax_result
      return(softmax_result @ v,(k,v))

class MultiHeadAttention(torch.nn.Module):
  def __init__(self,n_heads,n_embd,block_size,scale_attn):
      super().__init__()
      head_size = n_embd // n_heads
      self.heads = torch.nn.ModuleList([Head(head_size,block_size,n_embd,scale_attn) for _ in range(n_heads)])
      self.proj = torch.nn.Linear(n_embd,n_embd,bias=True)
    
  def forward(self,x,cache=None):
      if cache is None:
        cache = [None] * len(self.heads)
      outputs = []
      new_caches = []
      for h,c in zip(self.heads,cache):
        out,new_c = h(x,c)
        outputs.append(out)
        new_caches.append(new_c)
      concat = torch.cat(outputs,dim=-1)
      return self.proj(concat),new_caches
    
class MLP(torch.nn.Module):
  def __init__(self,n_embd):
    super().__init__()
    self.layer = torch.nn.Linear(n_embd,4*n_embd,bias=True)
    self.relu = torch.nn.ReLU()
    self.second_layer = torch.nn.Linear(4*n_embd,n_embd,bias=True)
    
  def forward(self,x):
    hidden = self.layer(x)
    hidden_relu = self.relu(hidden)
    mlp_output = self.second_layer(hidden_relu)
    return mlp_output
      
class Block(torch.nn.Module):
  def __init__(self,n_heads,n_embd,block_size,scale_attn):
    super().__init__()
    self.ln1 = torch.nn.LayerNorm(n_embd)
    self.attn = MultiHeadAttention(n_heads,n_embd,block_size,scale_attn)
    self.ln2 = torch.nn.LayerNorm(n_embd)
    self.mlp = MLP(n_embd)
    
  def forward(self,x,cache=None):
     attn_out, new_cache = self.attn(self.ln1(x),cache)
     x = x + attn_out
     x = x + self.mlp(self.ln2(x))
     return x, new_cache
    
class TinyLM(torch.nn.Module):
  def __init__(self,vocab_size,n_embd,n_heads,n_layer,block_size,scale_attn):
    super().__init__()
    self.token_emb = torch.nn.Embedding(vocab_size,n_embd)
    self.pos_emb = torch.nn.Embedding(block_size,n_embd)
    self.blocks = torch.nn.Sequential(*[Block(n_heads,n_embd,block_size,scale_attn) for _ in range(n_layer)])
    self.ln_f = torch.nn.LayerNorm(n_embd)
    self.lm_head = torch.nn.Linear(n_embd,vocab_size)
    self.block_size = block_size

  def forward(self,idx,cache=None,start_pos=0):
    B,T = idx.shape
    tok = self.token_emb(idx)
    pos = self.pos_emb(torch.arange(start_pos,start_pos+T,device=idx.device))
    x = tok + pos
    if cache is None:
      cache = [None]*len(self.blocks)
    new_caches = []
    for block, c in zip(self.blocks,cache):
      x,new_c = block(x,c)
      new_caches.append(new_c)
    x = self.ln_f(x)
    logits = self.lm_head(x)
    return logits, new_caches
    
  def generate(self,idx,max_new_tokens):
    with torch.no_grad():
      for _ in range(max_new_tokens):
        idx_copy = idx[:,-(self.block_size):]
        logits, _ = self(idx_copy)
        softmax_result = torch.softmax(logits[:,-1,:],dim=-1)
        next_id = torch.multinomial(softmax_result,num_samples=1)
        idx = torch.cat([idx,next_id],dim=1)
      return idx

  def generate_cached(self,idx,max_new_tokens):
    with torch.no_grad():
      logits,cache = self(idx)
      for _ in range(max_new_tokens):
          softmax_result = torch.softmax(logits[:,-1,:],dim=-1)
          next_id = torch.multinomial(softmax_result,num_samples=1)
          idx = torch.cat([idx,next_id],dim=1)
          logits, cache = self(next_id,cache,start_pos=idx.shape[1]-1)
      return idx
        
        
        






    

