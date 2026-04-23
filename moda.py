import torch
import torch.nn as nn
import torch.nn.functional as F

d_model = 64
T = 16
B = 32
L = 16
vocab_size = 65


class Attention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.query = nn.Linear(d_model,d_model)
        self.key = nn.Linear(d_model,d_model)
        self.value = nn.Linear(d_model,d_model)
        self.d_model = d_model
        self.register_buffer('tril', torch.tril(torch.ones((T,T))))
    def forward(self, x, depth_bank):
        T = x.shape[1]
        L_prev = len(depth_bank)
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        if L_prev>0:
            Ks = [k for k,v in depth_bank]
            Vs = [v for k,v in depth_bank]
            K_depth = torch.cat(Ks, dim=-2)
            V_depth = torch.cat(Vs, dim=-2)
            K_all = torch.cat([K_depth, k], dim=-2)
            V_all = torch.cat([V_depth, v], dim = -2)
        else:
            K_all = k
            V_all = v
        wei = q @ K_all.transpose(-2,-1) / self.d_model ** 0.5
        wei = wei.masked_fill(self.tril[:T,:T].repeat(1,1+L_prev) == 0,  float('-inf'))
        wei = F.softmax(wei, dim=-1)
        out = wei@V_all
        return out,k,v
class Block(nn.Module):
    def __init__(self,d_model):
        super().__init__()
        self.attn = Attention(d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model,4*d_model),
            nn.ReLU(),
            nn.Linear(4*d_model, d_model)
        )
    def forward(self, x, depth_bank):
        norm = self.ln1(x)
        out,k,v = self.attn(norm, depth_bank)
        x = x + out
        norm = self.ln2(x)
        out = self.mlp(norm)
        x = x + out
        return x, k, v
class Model(nn.Module):
    def __init__(self, d_model, n_layers, T, vocab_size):
        super().__init__()
        self.tok_embd = nn.Embedding(vocab_size,d_model)
        self.pos_embd = nn.Embedding(T,d_model)
        self.blocks = nn.ModuleList([Block(d_model) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)
        self.f_proj = nn.Linear(d_model, vocab_size)
    def forward(self,x):
        B,T = x.shape
        tok_emb = self.tok_embd(x)
        pos_emb = self.pos_embd(torch.arange(T, device=x.device))
        x = tok_emb + pos_emb
        depth_bank = []
        for block in self.blocks:
            x,k,v = block(x,depth_bank)
            depth_bank.append((k,v))
        x = self.ln(x)
        x = self.f_proj(x)
        return x

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -T:]
            logits = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_idx], dim=1)
        return idx
if __name__ == "__main__":
    import os
    torch.manual_seed(0)
    _HERE = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(_HERE, 'shakespeare.txt'), 'r', encoding='utf-8') as f:
        text = f.read()
    chars = sorted(set(text))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda ids: ''.join(itos[i] for i in ids)

    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    def get_batch(split):
        d = train_data if split == 'train' else val_data
        ix = torch.randint(len(d) - T, (B,))
        x = torch.stack([d[i:i+T] for i in ix])
        y = torch.stack([d[i+1:i+T+1] for i in ix])
        return x.to(device), y.to(device)

    model = Model(d_model=d_model, n_layers=L, T=T, vocab_size=vocab_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    max_iters = 10000
    eval_interval = 200

    for it in range(max_iters):
        x, y = get_batch('train')
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if it % eval_interval == 0 or it == max_iters - 1:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batch('val')
                vlogits = model(vx)
                vloss = F.cross_entropy(vlogits.view(-1, vocab_size), vy.view(-1))
            model.train()
            print(f"step {it}: train {loss.item():.4f}  val {vloss.item():.4f}")

    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(start, max_new_tokens=200)
    print("\n--- sample ---")
    print(decode(generated[0].tolist()))