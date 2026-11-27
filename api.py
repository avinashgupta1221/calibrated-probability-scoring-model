import json
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from src.data import Vocabulary, tokenize, SOS, EOS
from src.model import Seq2SeqAttention

app = FastAPI(title="Machine Translation Attention API",
              description="English-to-French translation with token-level Bahdanau attention.")

class TranslationRequest(BaseModel):
    text: str
    max_tokens: int = 30

def get_resources():
    vp, mp = Path("artifacts/vocabularies.json"), Path("artifacts/attention_model.pt")
    if not vp.exists() or not mp.exists():
        raise FileNotFoundError("Train the model first using python train.py")
    data = json.loads(vp.read_text(encoding="utf-8"))
    src, tgt = Vocabulary(), Vocabulary()
    src.itos, tgt.itos = data["src"], data["tgt"]
    src.stoi = {w:i for i,w in enumerate(src.itos)}
    tgt.stoi = {w:i for i,w in enumerate(tgt.itos)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Seq2SeqAttention(len(src.itos), len(tgt.itos)).to(device)
    model.load_state_dict(torch.load(mp, map_location=device)); model.eval()
    return model, src, tgt

@app.get("/")
def root():
    return {"message": "Attention translation API", "endpoint": "POST /translate"}

@app.post("/translate")
def translate(request: TranslationRequest):
    try:
        model, src, tgt = get_resources()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    source_tokens = tokenize(request.text)[:29]
    ids, weights = model.translate(src.encode(request.text), src.stoi[SOS],
                                   tgt.stoi[EOS], max_steps=request.max_tokens)
    return {
        "source_tokens": ["<sos>"] + source_tokens + ["<eos>"],
        "translation": tgt.decode(ids),
        "target_tokens": [tgt.itos[i] for i in ids],
        "attention": [row[:len(source_tokens)+2] for row in weights]
    }
