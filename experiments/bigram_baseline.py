import torch

#bigram
class Bigram(torch.nn.Module):
  def __init__(self,vocab_size):
    super().__init__()
    self.table = torch.nn.Embedding(vocab_size,vocab_size)
  def forward(self,idx):
    result = self.table(idx)
    return result
  def generate(self,prompt_ids,max_chars):
   with torch.no_grad():
    for _ in range(max_chars):
      prompt_ids_copy = prompt_ids[:,-1:]
      result = self(prompt_ids_copy)
      softmax_result = torch.softmax(result[:,-1,:],dim=-1)
      next_id = torch.multinomial(softmax_result,num_samples=1)
      prompt_ids = torch.cat([prompt_ids,next_id],dim=1)
    return prompt_ids

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
set_seed(cfg.seed)
data = load_stories(cfg.data_slice)
train_stories,val_stories = split_stories(data,cfg.val_fraction,cfg.seed)
tok = CharTokenizer(train_stories)
train_ids = encode_stories(train_stories,tok)
val_ids = encode_stories(val_stories,tok)
tiny_bigram = Bigram(tok.vocab_size)
tiny_bigram = tiny_bigram.to(device)
optimizer = torch.optim.AdamW(tiny_bigram.parameters(),cfg.learning_rate)



for num in range(cfg.max_steps):
  x,y = get_batch(train_ids,cfg.batch_size,cfg.block_size)
  x = x.to(device)
  y = y.to(device)
  logits = tiny_bigram(x)
  #compare loss
  B,T,C = logits.shape
  logits_flat = logits.view(-1,C)
  y_flat = y.view(-1)
  loss = torch.nn.functional.cross_entropy(logits_flat,y_flat)
  #optimizer
  lr = get_lr(num,cfg)
  for group in optimizer.param_groups:
    group['lr'] = lr
  optimizer.zero_grad()
  loss.backward()
  optimizer.step()

  if num % cfg.eval_interval == 0:
    val_total = 0
    with torch.no_grad():
      for _ in range(cfg.eval_iters):
        v_x,v_y = get_batch(val_ids,cfg.batch_size,cfg.block_size)
        v_x = v_x.to(device)
        v_y = v_y.to(device)
        v_logits = tiny_bigram(v_x)
        v_B,v_T,v_C = v_logits.shape
        v_logits_flat = v_logits.view(-1,v_C)
        v_y_flat = v_y.view(-1)

        val_loss = torch.nn.functional.cross_entropy(v_logits_flat,v_y_flat)
        val_total += val_loss.item()

    val_average_loss = val_total/cfg.eval_iters
    #print(f"step {num}: train: {loss.item():.3f}, val: {val_average_loss:.3f}")

sentence = "Once upon a time"
prompt_id = tok.encode(sentence)
prompt_id_tensor = torch.tensor([prompt_id],dtype=torch.long)
prompt_id_tensor = prompt_id_tensor.to(device)
result = tiny_bigram.generate(prompt_id_tensor,200)
print(tok.decode(result[0].tolist()))








