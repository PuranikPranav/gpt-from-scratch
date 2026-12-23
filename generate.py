import argparse
import torch
from model import GPTConfig, GPTLanguageModel

parser = argparse.ArgumentParser(description="Generate text from a trained model")
parser.add_argument('--prompt', default='\n')
parser.add_argument('--max_tokens', type=int, default=500)
parser.add_argument('--ckpt', default='out/ckpt.pt')
parser.add_argument('--seed', type=int, default=1337)
args = parser.parse_args()

device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
torch.manual_seed(args.seed)

ckpt = torch.load(args.ckpt, map_location=device)
model = GPTLanguageModel(GPTConfig(**ckpt['config'])).to(device)
model.load_state_dict(ckpt['model'])
model.eval()  # turns dropout off

chars = ckpt['chars']
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]           # takes a string, outputs a list of integers
decode = lambda l: ''.join([itos[i] for i in l])  # takes a list of integers, outputs a string

# the model only knows the characters it was trained on
unknown = sorted(set(args.prompt) - set(chars))
if not args.prompt or unknown:
    parser.error(f"the prompt has characters the model never saw: {unknown}" if unknown else "the prompt is empty")

context = torch.tensor([encode(args.prompt)], dtype=torch.long, device=device)
print(decode(model.generate(context, max_tokens=args.max_tokens)[0].tolist()))
