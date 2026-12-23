# draws loss_curve.png from the losses that train.py saved
import torch
import matplotlib.pyplot as plt

steps, train, val = zip(*torch.load('out/ckpt.pt', map_location='cpu')['history'])
plt.figure(figsize=(7, 4))
plt.plot(steps, train, marker='o', label='train')
plt.plot(steps, val, marker='o', label='val')
plt.xlabel('step')
plt.ylabel('cross-entropy loss')
plt.legend()
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150)
