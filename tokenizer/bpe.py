# the two building blocks of byte pair encoding, shared by both tokenizers

# count how often each pair of neighbouring ids occurs
def get_stats(ids):
    counter = {}
    for id1, id2 in zip(ids[:-1], ids[1:]):
        counter[(id1, id2)] = counter.get((id1, id2), 0) + 1
    return counter

# every time we see the pair in the ids list, we replace it with new_idx
def merge(ids, pair, new_idx):
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
            new_ids.append(new_idx)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids
