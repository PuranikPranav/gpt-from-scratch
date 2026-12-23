import pytest
from tokenizer import BasicTokenizer, RegexTokenizer
from tokenizer.bpe import get_stats, merge

TRAIN_TEXT = "the cat sat on the mat. the other cat sat on the hat, in 2024! " * 5
TEXTS = [
    "",
    "a",
    "the cat sat on the mat.",
    "words that were never in the training text?!",
    "안녕하세요 👋 (hello in Korean!)",
    "tabs\tand\n\nnewlines   and spaces  ",
]

@pytest.fixture(params=[BasicTokenizer, RegexTokenizer])
def tok(request):
    t = request.param(276)  # 20 merges
    t.train(TRAIN_TEXT)
    return t

def test_get_stats():
    assert get_stats([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}

def test_merge():
    assert merge([5, 6, 6, 7, 9, 1], (6, 7), 99) == [5, 6, 99, 9, 1]
    assert merge([1, 1, 1], (1, 1), 256) == [256, 1]

# the classic example from https://en.wikipedia.org/wiki/Byte_pair_encoding
def test_known_merges():
    t = BasicTokenizer(259)
    t.train("aaabdaaabac")
    assert t.encode("aaabdaaabac") == [258, 100, 258, 97, 99]

@pytest.mark.parametrize("text", TEXTS)
def test_decode_undoes_encode(tok, text):
    assert tok.decode(tok.encode(text)) == text

def test_encode_compresses(tok):
    assert len(tok.encode(TRAIN_TEXT)) < len(TRAIN_TEXT.encode("utf-8"))

def test_vocab_size(tok):
    assert len(tok.vocab) == 276 and len(tok.merges) == 20

# in "e t" the space belongs to the next word, so no token may have a letter before a space
def test_regex_merges_stay_inside_chunks():
    t = RegexTokenizer(276)
    t.train(TRAIN_TEXT)
    assert not any(b" " in t.vocab[idx][1:] for idx in range(256, 276))
