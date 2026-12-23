# gpt-from-scratch

A byte pair encoding (BPE) tokenizer and a GPT language model, written from scratch in Python and PyTorch.

Based on Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) course. I wrote the code while following the GPT and tokenizer lectures, then turned my notebooks and scripts into this repo.

## What's here

```
tokenizer/      BasicTokenizer and RegexTokenizer (BPE with GPT-4's split pattern)
model/gpt.py    the Transformer: attention heads, feed-forward layers, blocks, generation
train.py        trains the GPT on Tiny Shakespeare
generate.py     give it a prompt, get text back
plot_loss.py    draws the loss curve of a finished run
tests/          tests for the tokenizers and the model
```

For now the two halves are separate: the GPT works on single characters and does not use the tokenizer yet.

## Run it

```bash
pip install -r requirements.txt
pytest                                 # run from this folder
python train.py                        # downloads the dataset, saves out/ckpt.pt
python generate.py --prompt "ROMEO:"
python plot_loss.py                    # saves loss_curve.png
```

A full training run is 5000 steps. On an Apple M2 one step takes about 2.3 s, so expect roughly 4 hours including the evaluations. For a quick try, use `python train.py --max_iters 100`; most of that time is the loss evaluations before and after training.

## The tokenizer

```python
from tokenizer import RegexTokenizer

tok = RegexTokenizer(276)              # 256 bytes + 20 merges
tok.train(open('data/input.txt').read())
ids = tok.encode("To be, or not to be")
tok.decode(ids)                        # "To be, or not to be"
```

It starts from the 256 possible bytes and repeatedly merges the most frequent neighbouring pair into a new token. `RegexTokenizer` first splits the text into words, numbers and punctuation, so that no merge crosses those boundaries.

Trained on Tiny Shakespeare, just 20 merges shorten the text from 1,115,394 bytes to 907,349 tokens (1.23x), and decoding gives back the original text exactly. The merges it learns include ` the`, `ou`, `ll` and `:\n`.

## The model

A decoder-only Transformer with 10.8M parameters: 6 layers, 6 attention heads, 384-dimensional embeddings and a context of 256 characters. It uses pre-LayerNorm, residual connections, learned position embeddings and dropout of 0.2.

The tests check that a token cannot see the ones after it, that the untrained loss is close to random guessing (ln 65 = 4.17), and that a small version can overfit one batch.

## Planned

- [ ] Full training run, with its loss curve and sample text shown here
- [ ] Train the GPT on tokens from my own tokenizer and compare with characters
- [ ] Match OpenAI's `tiktoken` output for GPT-4
- [ ] Reproduce GPT-2 (124M) and load OpenAI's weights
- [ ] An experiment of my own, such as how vocabulary size affects the model
