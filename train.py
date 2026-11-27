import argparse, json, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from src.data import load_parallel_data, Vocabulary, PAD
from src.model import Seq2SeqAttention

class ParallelDataset(Dataset):
    def __init__(self, pairs, src_vocab, tgt_vocab, max_length):
        self.items = [(src_vocab.encode(a, max_length), tgt_vocab.encode(b, max_length)) for a,b in pairs]
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def collate(batch):
    src, tgt = zip(*batch)
    max_s, max_t = max(map(len, src)), max(map(len, tgt))
    src = [x + [0]*(max_s-len(x)) for x in src]
    tgt = [x + [0]*(max_t-len(x)) for x in tgt]
    return torch.tensor(src), torch.tensor(tgt)

def main(args):
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Loading OPUS Books en-fr corpus...")
    pairs = load_parallel_data(args.max_pairs)
    split = int(len(pairs)*0.9)
    train_pairs, val_pairs = pairs[:split], pairs[split:]
    src_vocab, tgt_vocab = Vocabulary(), Vocabulary()
    src_vocab.build([x for x,_ in train_pairs])
    tgt_vocab.build([y for _,y in train_pairs])
    train_ds = ParallelDataset(train_pairs, src_vocab, tgt_vocab, args.max_length)
    val_ds = ParallelDataset(val_pairs, src_vocab, tgt_vocab, args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = Seq2SeqAttention(len(src_vocab.itos), len(tgt_vocab.itos),
                             args.embedding_dim, args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    history = {"train_loss": [], "validation_loss": []}
    best = float("inf")
    Path("artifacts").mkdir(exist_ok=True)

    for epoch in range(args.epochs):
        model.train(); total = 0
        for src, tgt in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            logits = model(src, tgt, teacher_forcing=args.teacher_forcing)
            loss = criterion(logits.reshape(-1, logits.size(-1)), tgt[:,1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        train_loss = total / max(1, len(train_loader))

        model.eval(); val_total = 0
        with torch.no_grad():
            for src, tgt in val_loader:
                src, tgt = src.to(device), tgt.to(device)
                logits = model(src, tgt, teacher_forcing=0)
                val_total += criterion(logits.reshape(-1, logits.size(-1)), tgt[:,1:].reshape(-1)).item()
        val_loss = val_total / max(1, len(val_loader))
        history["train_loss"].append(train_loss); history["validation_loss"].append(val_loss)
        print(f"Epoch {epoch+1}: train={train_loss:.4f}, validation={val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), "artifacts/attention_model.pt")
            with open("artifacts/vocabularies.json", "w", encoding="utf-8") as f:
                json.dump({"src":src_vocab.itos, "tgt":tgt_vocab.itos}, f, ensure_ascii=False)

    with open("artifacts/training_history.json","w") as f: json.dump(history,f,indent=2)
    plt.figure(figsize=(8,5))
    plt.plot(history["train_loss"], label="Training")
    plt.plot(history["validation_loss"], label="Validation")
    plt.xlabel("Epoch"); plt.ylabel("Cross-entropy loss"); plt.title("Training and validation loss")
    plt.legend(); plt.grid(alpha=.25); plt.tight_layout()
    plt.savefig("artifacts/loss_curve.png", dpi=160)
    print("Training complete. Model artifacts saved in ./artifacts")

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--max-pairs",type=int,default=12000)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--max-length",type=int,default=30)
    p.add_argument("--embedding-dim",type=int,default=128)
    p.add_argument("--hidden-size",type=int,default=256)
    p.add_argument("--teacher-forcing",type=float,default=.5)
    p.add_argument("--lr",type=float,default=.001)
    main(p.parse_args())
