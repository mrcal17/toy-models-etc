# toy-models-etc

Small, self-contained implementations of core ML architectures, written from
scratch as part of a self-directed ML study program. Each file is a single
runnable script that trains a model and shows output.

The goal wasn't production code — it was to internalize each architecture by
writing it end-to-end without library abstractions.

## Files

| File | What it is |
|---|---|
| `micrograd.py` | Scalar-valued autograd engine with `Value`, `Neuron`, `Layer`, `MLP`. Lecture 1 of Karpathy's nn-zero-to-hero. |
| `gpt.py` | Decoder-only transformer trained on tiny Shakespeare. Multi-head attention, pre-norm blocks, residual connections, cross-entropy over next-token logits. |
| `moda.py` | Mixture-of-Depths-of-Attention variant. Each block's attention sees keys/values from all prior blocks' depths, not just the current one. |
| `gan.py` | DCGAN on MNIST. Generator upsamples via `ConvTranspose2d`, discriminator downsamples via strided `Conv2d`. BCE with logits, Adam(0.5, 0.999). |
| `diffusion.py` | Toy diffusion UNet on MNIST. Linear beta schedule (T=1000), time embeddings added at the bottleneck, skip connections between down/up paths, BatchNorm throughout. |
| `bandits.py` | 10-armed Bernoulli bandit with epsilon-greedy and incremental sample-mean updates. |
| `gridworld.py` | 5x5 gridworld with Actor-Critic. Policy MLP + value critic, GAE-style advantages (returns − V), entropy bonus. |
| `conv_calc.py` | Helper for computing output sizes of `Conv2d`, `ConvTranspose2d`, and `MaxPool2d` layer chains. Used while designing the diffusion UNet. |
| `shakespeare.txt` | Tiny Shakespeare corpus, used by `gpt.py` and `moda.py`. |

## Running

Each script is standalone:

```bash
python gpt.py
python gan.py
python diffusion.py
# etc.
```

CUDA is used when available, otherwise CPU. MNIST files auto-download to
`./data/` on first run of the image models.

## Not included (but covered in the study program)

- Bigram counting + neural models (makemore)
- MLP language model with embeddings + batch norm
- REINFORCE, tabular Q-learning, DQN (earlier iterations of the RL module,
  superseded by `gridworld.py`)
