import os
import torch
import torch.nn as nn
import torch.nn.functional as F
device = 'cuda' if torch.cuda.is_available() else 'cpu'


# --- Data loading ---
_HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(_HERE, 'shakespeare.txt'), 'r') as f:
    text = f.read()

chars = sorted(list(set(text)))

vocab_size = len(chars)
n_embd = 64
block_size = 32
n_head = 4
n_layer = 6
batch_size = 4

# Char <-> int mappings
stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for ch,i in stoi.items()}
encode = lambda s: [stoi[ch] for ch in s]
decode = lambda s: ''.join([itos[index] for index in s])

data = torch.tensor(encode(text))               # (len(text),)  — full corpus as int IDs
n = int(.9*len(data))
train_data = data[:n]                           # (0.9*len(data),)
val_data = data[n:]                             # (0.1*len(data),)


def get_batch(split):
    # Pick batch_size random start positions, each produces a (block_size,) slice.
    # y is x shifted by 1 so each position's target is the NEXT token.
    if split == 'train':
         d=train_data
    else:
        d=val_data
    ix = torch.randint(len(d)-block_size, (batch_size,))                    # (B,)        — B random starts
    x = torch.stack([d[i: i+block_size] for i in ix])                       # (B, T)      — input tokens
    y = torch.stack([d[i+1:i+block_size+1] for i in ix])                    # (B, T)      — target tokens (next-char for each pos)
    x, y = x.to(device), y.to(device)
    return x,y


# --- Model ---
# Forward-pass pipeline (big picture):
#   (B, T) int IDs
#     -> token_embedding + position_embedding
#   (B, T, n_embd)
#     -> n_layer Blocks (each: pre-LN -> attention -> residual, pre-LN -> FF -> residual)
#   (B, T, n_embd)
#     -> final LayerNorm -> lm_head
#   (B, T, vocab_size) logits
#     -> reshape + cross_entropy(targets) -> scalar loss

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, n_embd)             # lookup: int ID -> (n_embd,) vector
        self.position_embedding = nn.Embedding(block_size, n_embd)          # lookup: position idx -> (n_embd,) vector
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)                                    # final norm, stabilizes logits
        self.lm_head = nn.Linear(n_embd, vocab_size)                        # (n_embd,) -> (vocab_size,) scores
    def forward(self, x, targets=None):
        # x: (B, T) int IDs.  targets (if given): (B, T) next-token ids.
        B,T = x.shape
        tok_emb = self.token_embedding(x)                                   # (B, T, n_embd)   — each token -> learned vector
        pos_emb = self.position_embedding(torch.arange(T, device=x.device)) # (T, n_embd)      — each position -> learned vector
        x = tok_emb + pos_emb                                               # (B, T, n_embd)   — broadcast-add: identity + position
        x = self.blocks(x)                                                  # (B, T, n_embd)   — tokens gather + process context
        x = self.ln_f(x)                                                    # (B, T, n_embd)
        logits = self.lm_head(x)                                            # (B, T, vocab_size) — per-position next-token scores
        if targets is None:
            loss = None
        else:
            # cross_entropy expects (N, C) logits + (N,) targets — flatten B*T into N.
            logits = logits.view(B*T, vocab_size)                           # (B*T, vocab_size)
            targets = targets.view(B*T)                                     # (B*T,)
            loss = F.cross_entropy(logits, targets)                         # scalar
        return logits, loss
    def generator(self, idx, max_new_tokens):
        # idx: (B, T_current) — sampled so far. Append one token per iteration.
        for _ in range(max_new_tokens):
            idx_crop = idx[:, -block_size:]                                 # (B, <=block_size) — only last block_size fit in pos_emb
            logits, loss = self(idx_crop)                                   # logits: (B, T, vocab_size)
            logits = logits[:, -1, :]                                       # (B, vocab_size)  — keep only the last time step
            probs = F.softmax(logits, dim=-1)                               # (B, vocab_size)  — normalize to a distribution
            idx_next = torch.multinomial(probs, num_samples=1)              # (B, 1)           — sample one token per batch
            idx = torch.cat((idx, idx_next), dim=1)                         # (B, T_current+1) — append new token
        return idx


# Single attention head. Communicates info between tokens via Q/K matching,
# then pulls V content from matched tokens.
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, False)                    # (n_embd,) -> (head_size,) — "what am I looking for"
        self.key   = nn.Linear(n_embd, head_size, False)                    # (n_embd,) -> (head_size,) — "what label do I offer"
        self.value = nn.Linear(n_embd, head_size, False)                    # (n_embd,) -> (head_size,) — "what content do I carry"
    def forward(self, x):
        # x: (B, T, n_embd)
        q = self.query(x)                                                   # (B, T, head_size)
        k = self.key(x)                                                     # (B, T, head_size)
        v = self.value(x)                                                   # (B, T, head_size)
        # Dot product every query with every key -> token-to-token score matrix.
        # Collapsing dim is head_size (so each wei[i,j] is a scalar match).
        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-.5                    # (B, T, T)        — raw attention scores
        T = x.shape[1]
        mask = torch.tril(torch.ones(T, T, device=x.device))                # (T, T)           — 1s lower triangle (past), 0s upper (future)
        wei = wei.masked_fill(mask==0, -float('inf'))                       # (B, T, T)        — future -> -inf so softmax zeros them
        wei = F.softmax(wei, dim=-1)                                        # (B, T, T)        — each row sums to 1
        return wei @ v                                                      # (B, T, head_size) — weighted sum of V vectors per token


# Run num_heads independent heads in parallel, concat, then mix with proj.
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for i in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)                               # mixes concatenated head outputs (glue, not just side-by-side)
    def forward(self, x):
        # x: (B, T, n_embd).  Each head returns (B, T, head_size); concat -> (B, T, num_heads*head_size) = (B, T, n_embd).
        out = torch.cat([h(x) for h in self.heads], dim=-1)                 # (B, T, n_embd)
        out = self.proj(out)                                                # (B, T, n_embd)
        return out


# Per-position MLP. Does NOT mix across tokens — each position processed independently.
# 4x expansion is the standard transformer convention (more capacity for the ReLU).
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4*n_embd),                                    # (B, T, n_embd) -> (B, T, 4*n_embd)
            nn.ReLU(),
            nn.Linear(4*n_embd, n_embd)                                     # (B, T, 4*n_embd) -> (B, T, n_embd)
        )
    def forward(self, x):
        out = self.net(x)                                                   # (B, T, n_embd)
        return out


# One transformer block: communicate (attention), then compute (feedforward).
# Pre-norm (ln before sublayer) + residual (x + ...) both apply to each sublayer.
class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa   = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1  = nn.LayerNorm(n_embd)
        self.ln2  = nn.LayerNorm(n_embd)
    def forward(self, x):
        # x: (B, T, n_embd) throughout — shape preserved.
        x = x + self.sa(self.ln1(x))                                        # pre-norm -> attention -> residual
        x = x + self.ffwd(self.ln2(x))                                      # pre-norm -> feedforward -> residual
        return x


# --- Training ---
model = GPT()
model = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=.001)

for step in range(10000):
    xb, yb = get_batch('train')                                             # xb, yb: (B, T)
    logits, loss = model(xb, yb)                                            # logits: (B*T, vocab_size), loss: scalar
    optimizer.zero_grad()                                                   # clear prior gradients
    loss.backward()                                                         # compute new gradients
    optimizer.step()                                                        # apply update using gradients + Adam state
    if step % 500 == 0: print(f"{loss.item():.4f}")

# --- Generation ---
start = torch.zeros((1, 1), dtype=torch.long, device=device)                # (1, 1) — single-batch seed token (id 0)
output_ids = model.generator(start, max_new_tokens=200)[0].tolist()         # (1, 201) -> [0] -> (201,) python list
print(decode(output_ids))
