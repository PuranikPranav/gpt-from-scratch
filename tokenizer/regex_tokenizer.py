import regex as re    # not the built-in re
from .bpe import get_stats, merge

# GPT-4's split pattern, so a merge never crosses a word, number or punctuation boundary
GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

class RegexTokenizer:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.num_merges = self.vocab_size - 256
        self.merges = {}
        self.vocab = {idx:bytes([idx]) for idx in range(256)}
        self.pattern = GPT4_SPLIT_PATTERN

    def train(self, text):
        chunks = re.findall(self.pattern, text)
        tokens = [list(chunk.encode("utf-8")) for chunk in chunks]
        for i in range(self.num_merges):
            stats = {}
            for chunk_ids in tokens:
                for pair, count in get_stats(chunk_ids).items():
                    stats[pair] = stats.get(pair,0) + count    # what's already there (or 0) + count
            top_pair = max(stats, key=stats.get)
            new_idx = 256 + i
            tokens = [merge(chunk_ids, top_pair, new_idx) for chunk_ids in tokens]
            self.merges[top_pair] = new_idx
        for (id1,id2), idx in self.merges.items():
            self.vocab[idx] = self.vocab[id1] + self.vocab[id2]
        return self.vocab, self.merges

    def encode(self, text):
        chunks = re.findall(self.pattern, text)      # same split as in train
        ids = []                                     # final flat list for the whole text
        for chunk in chunks:
            tokens = list(chunk.encode("utf-8"))     # this chunk only
            while len(tokens) >= 2:
                stats = get_stats(tokens)
                pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))
                if pair not in self.merges:
                    break                            # done with this chunk, go to the next
                new_idx = self.merges[pair]
                tokens = merge(tokens, pair, new_idx)
            ids.extend(tokens)                       # add this chunk's ids to the result
        return ids

    def decode(self, tokens):
        tokens = b"".join(self.vocab[idx] for idx in tokens)
        text = tokens.decode("utf-8", errors="replace")
        return text
