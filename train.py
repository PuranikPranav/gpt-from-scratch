import argparse
import os
import urllib.request
from dataclasses import asdict
import torch
from model import GPTConfig, GPTLanguageModel

# hyperparameters (the model's own are in model/gpt.py)
batch_size = 64  # how many independent sequences will we process in parallel?
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200
device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
# ------------

parser = argparse.ArgumentParser(description="Train the GPT on Tiny Shakespeare")
parser.add_argument('--max_iters', type=int, default=max_iters)
parser.add_argument('--out', default='out/ckpt.pt', help="where to save the trained model")
args = parser.parse_args()
max_iters = args.max_iters

torch.manual_seed(1337)

# download the tiny shakespeare dataset (only the first time)
if not os.path.exists('data/input.txt'):
    os.makedirs('data', exist_ok=True)
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "data/input.txt")

with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
chars = sorted(list(set(text)))
# create a mapping from characters to integers
stoi = {ch: i for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]  # takes a string, outputs a list of integers

config = GPTConfig(vocab_size=len(chars))
block_size = config.block_size

# train and validation splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))  # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

# data loading
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

model = GPTLanguageModel(config).to(device)
print(f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters, training on {device}")

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
history = []  # (step, train loss, val loss)

def evaluate(step):
    losses = estimate_loss()
    print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}", flush=True)
    history.append((step, losses['train'].item(), losses['val'].item()))

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        evaluate(iter)

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

evaluate(max_iters)

# save everything generate.py and plot_loss.py need
os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
torch.save({'model': model.state_dict(), 'config': asdict(config), 'chars': chars, 'history': history}, args.out)
print(f"saved {args.out}")
