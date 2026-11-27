import re
import random
from collections import Counter
from datasets import load_dataset

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"

def tokenize(text):
    return re.findall(r"\w+|[^\w\s]", str(text).lower(), flags=re.UNICODE)

class Vocabulary:
    def __init__(self, min_freq=2, max_size=12000):
        self.min_freq, self.max_size = min_freq, max_size
        self.itos = [PAD, SOS, EOS, UNK]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def build(self, sentences):
        counts = Counter()
        for sentence in sentences:
            counts.update(tokenize(sentence))
        words = [w for w, c in counts.most_common(self.max_size - len(self.itos))
                 if c >= self.min_freq and w not in self.stoi]
        self.itos.extend(words)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def encode(self, sentence, max_length=30):
        tokens = tokenize(sentence)[:max_length-1]
        return [self.stoi[SOS]] + [self.stoi.get(t, self.stoi[UNK]) for t in tokens] + [self.stoi[EOS]]

    def decode(self, ids):
        words = []
        for idx in ids:
            token = self.itos[int(idx)]
            if token == EOS:
                break
            if token not in (PAD, SOS):
                words.append(token)
        return " ".join(words)

def load_parallel_data(max_pairs=12000, seed=42):
    # OPUS Books is a public parallel corpus with English/French translations.
    dataset = load_dataset("Helsinki-NLP/opus_books", "en-fr", split="train")
    pairs = []
    for row in dataset:
        item = row.get("translation", {})
        en, fr = item.get("en", "").strip(), item.get("fr", "").strip()
        if en and fr and len(tokenize(en)) <= 30 and len(tokenize(fr)) <= 30:
            pairs.append((en, fr))
        if len(pairs) >= max_pairs:
            break
    if len(pairs) < 10000:
        raise RuntimeError(f"Only {len(pairs)} usable pairs found; at least 10,000 are required.")
    random.Random(seed).shuffle(pairs)
    return pairs[:max_pairs]
