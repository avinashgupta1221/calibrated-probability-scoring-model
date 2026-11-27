import torch
from torch import nn

class BahdanauAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.encoder_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.decoder_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.score = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, source_mask):
        # decoder_hidden: [batch, hidden], encoder_outputs: [batch, src_len, hidden]
        energy = torch.tanh(
            self.encoder_projection(encoder_outputs) +
            self.decoder_projection(decoder_hidden).unsqueeze(1)
        )
        scores = self.score(energy).squeeze(-1)
        scores = scores.masked_fill(~source_mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights

class Seq2SeqAttention(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, embedding_dim=128, hidden_size=256):
        super().__init__()
        self.src_embedding = nn.Embedding(src_vocab_size, embedding_dim, padding_idx=0)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.LSTM(embedding_dim, hidden_size, batch_first=True)
        self.attention = BahdanauAttention(hidden_size)
        self.decoder = nn.LSTMCell(embedding_dim + hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size * 2 + embedding_dim, tgt_vocab_size)

    def forward(self, src, tgt, teacher_forcing=0.5):
        batch, src_len = src.shape
        source_mask = src.ne(0)
        enc_out, (h, c) = self.encoder(self.src_embedding(src))
        hidden, cell = h[-1], c[-1]
        input_token = tgt[:, 0]
        outputs = []
        for step in range(1, tgt.shape[1]):
            context, _ = self.attention(hidden, enc_out, source_mask)
            embedded = self.tgt_embedding(input_token)
            hidden, cell = self.decoder(torch.cat([embedded, context], dim=1), (hidden, cell))
            logits = self.output(torch.cat([hidden, context, embedded], dim=1))
            outputs.append(logits.unsqueeze(1))
            use_teacher = self.training and torch.rand(1).item() < teacher_forcing
            input_token = tgt[:, step] if use_teacher else logits.argmax(1)
        return torch.cat(outputs, dim=1)

    @torch.no_grad()
    def translate(self, src_ids, sos_id, eos_id, max_steps=30):
        self.eval()
        src = torch.tensor(src_ids, dtype=torch.long).unsqueeze(0)
        device = next(self.parameters()).device
        src = src.to(device)
        mask = src.ne(0)
        enc_out, (h, c) = self.encoder(self.src_embedding(src))
        hidden, cell = h[-1], c[-1]
        token = torch.tensor([sos_id], device=device)
        generated, attention_rows = [], []
        for _ in range(max_steps):
            context, weights = self.attention(hidden, enc_out, mask)
            embedded = self.tgt_embedding(token)
            hidden, cell = self.decoder(torch.cat([embedded, context], dim=1), (hidden, cell))
            logits = self.output(torch.cat([hidden, context, embedded], dim=1))
            token = logits.argmax(1)
            next_id = int(token.item())
            if next_id == eos_id:
                break
            generated.append(next_id)
            attention_rows.append(weights.squeeze(0).cpu().tolist())
        return generated, attention_rows
