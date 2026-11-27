import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from src.data import Vocabulary, tokenize, SOS, EOS
from src.model import Seq2SeqAttention

st.set_page_config(page_title="Attention Visualizer", page_icon="🧠", layout="wide")
st.title("🧠 Attention Visualizer for Machine Translation")
st.write("Enter an English sentence to translate it into French and inspect the model's token-level attention.")

@st.cache_resource
def load_model():
    vocab_path = Path("artifacts/vocabularies.json")
    model_path = Path("artifacts/attention_model.pt")
    if not vocab_path.exists() or not model_path.exists():
        return None
    data = json.loads(vocab_path.read_text(encoding="utf-8"))
    src_vocab, tgt_vocab = Vocabulary(), Vocabulary()
    src_vocab.itos, tgt_vocab.itos = data["src"], data["tgt"]
    src_vocab.stoi = {w:i for i,w in enumerate(src_vocab.itos)}
    tgt_vocab.stoi = {w:i for i,w in enumerate(tgt_vocab.itos)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Seq2SeqAttention(len(src_vocab.itos), len(tgt_vocab.itos)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model, src_vocab, tgt_vocab

loaded = load_model()
if loaded is None:
    st.warning("No trained model found. First run: `python train.py --max-pairs 12000 --epochs 10`")
else:
    model, src_vocab, tgt_vocab = loaded
    sentence = st.text_input("English source sentence", "I love this beautiful city.")
    max_steps = st.slider("Maximum generated tokens", 5, 40, 25)
    if st.button("Translate and visualize", type="primary"):
        src_tokens = tokenize(sentence)[:29]
        src_ids = src_vocab.encode(sentence)
        ids, weights = model.translate(src_ids, src_vocab.stoi[SOS], tgt_vocab.stoi[EOS], max_steps)
        translation = tgt_vocab.decode(ids)
        st.subheader("French translation")
        st.success(translation if translation else "(No output generated)")
        if weights:
            matrix = np.array(weights)[:, :len(src_ids)]
            source_labels = ["<sos>"] + src_tokens + ["<eos>"]
            source_labels = source_labels[:matrix.shape[1]]
            target_labels = [tgt_vocab.itos[i] for i in ids[:matrix.shape[0]]]
            fig, ax = plt.subplots(figsize=(max(8, len(source_labels)*.65), max(3, len(target_labels)*.45)))
            heat = ax.imshow(matrix, cmap="viridis", aspect="auto")
            ax.set_xticks(range(len(source_labels))); ax.set_xticklabels(source_labels, rotation=45, ha="right")
            ax.set_yticks(range(len(target_labels))); ax.set_yticklabels(target_labels)
            ax.set_xlabel("English source tokens"); ax.set_ylabel("Generated French tokens")
            ax.set_title("Bahdanau attention weights")
            fig.colorbar(heat, ax=ax, label="Attention weight")
            fig.tight_layout()
            st.pyplot(fig)
            st.caption("Each row shows how strongly the decoder attended to each source token while generating one French token.")
