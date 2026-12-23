from .bpe import get_stats, merge

# BPE straight on the UTF-8 bytes of the whole text, with no splitting first
class BasicTokenizer:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.num_merges = self.vocab_size - 256
        self.merges = {}
        self.vocab = {idx: bytes([idx]) for idx in range(256)}

    def train(self, text):
        ids = list(text.encode("utf-8"))
        for i in range(self.num_merges):
            stats = get_stats(ids)
            top_pair = max(stats, key=stats.get)
            new_idx = 256 + i
            ids = merge(ids, top_pair, new_idx)
            self.merges[top_pair] = new_idx
        for (p0, p1), idx in self.merges.items():
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]
        return self.vocab, self.merges

    def encode(self, text):
        tokens = list(text.encode("utf-8"))
        while len(tokens) >= 2:
            stats = get_stats(tokens)
            # the pair that was merged earliest in training goes first
            top_pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))
            if top_pair not in self.merges:
                break
            idx = self.merges[top_pair]
            tokens = merge(tokens, top_pair, idx)
        return tokens

    def decode(self, ids):
        # given ids (list of ints), return a python string
        tokens = b"".join(self.vocab[idx] for idx in ids)
        text = tokens.decode("utf-8", errors="replace")
        return text
