import math
import torch
from model import GPTConfig, GPTLanguageModel

config = GPTConfig(vocab_size=65, block_size=16, n_embd=32, num_heads=4, n_layer=2, dropout=0.0)

def make_model():
    torch.manual_seed(1337)
    return GPTLanguageModel(config)

def test_shapes_and_starting_loss():
    model = make_model()
    x = torch.randint(65, (4, 16))
    y = torch.randint(65, (4, 16))
    logits, loss = model(x)
    assert logits.shape == (4, 16, 65) and loss is None
    logits, loss = model(x, y)
    # an untrained model should be close to guessing uniformly, -ln(1/65) = 4.17
    assert abs(loss.item() - math.log(65)) < 0.7

# changing a later token must not change the predictions before it
def test_cannot_see_the_future():
    model = make_model().eval()
    x = torch.randint(65, (1, 16))
    x2 = x.clone()
    x2[0, 10] = (x2[0, 10] + 1) % 65
    a, _ = model(x)
    b, _ = model(x2)
    assert torch.allclose(a[0, :10], b[0, :10])
    assert not torch.allclose(a[0, 10:], b[0, 10:])

def test_can_overfit_one_batch():
    model = make_model()
    x = torch.randint(65, (4, 16))
    y = torch.randint(65, (4, 16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(200):
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1

def test_generate_past_block_size():
    model = make_model().eval()
    idx = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(idx, max_tokens=40)
    assert out.shape == (1, 41)
    assert out.max().item() < 65
