from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, src: torch.Tensor, lengths: torch.Tensor | None = None):
        # src: [B, T]
        emb = self.embedding(src)
        if lengths is not None:
            emb = nn.utils.rnn.pack_padded_sequence(
                emb, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
        outputs, hidden = self.gru(emb)
        if lengths is not None:
            outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
        # hidden: [2*layers, B, H] -> take last layer fwd + bwd
        h_fwd = hidden[-2]
        h_bwd = hidden[-1]
        h = torch.cat([h_fwd, h_bwd], dim=1)
        s0 = torch.tanh(self.fc(h)).unsqueeze(0)
        return outputs, s0


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim: int, enc_dim: int):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.U = nn.Linear(enc_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, dec_hidden: torch.Tensor, enc_outputs: torch.Tensor, mask: torch.Tensor):
        # dec_hidden: [B, H], enc_outputs: [B, T, 2H], mask: [B, T]
        score = self.v(torch.tanh(self.W(dec_hidden).unsqueeze(1) + self.U(enc_outputs))).squeeze(-1)
        score = score.masked_fill(~mask, float("-inf"))
        attn = F.softmax(score, dim=1)
        ctx = torch.bmm(attn.unsqueeze(1), enc_outputs).squeeze(1)
        return ctx, attn


class Decoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        enc_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attn = BahdanauAttention(hidden_dim, enc_dim)
        self.gru = nn.GRUCell(embed_dim + enc_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim + enc_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward_step(self, prev_token: torch.Tensor, dec_hidden: torch.Tensor, enc_outputs: torch.Tensor, mask: torch.Tensor):
        emb = self.dropout(self.embedding(prev_token))
        ctx, _ = self.attn(dec_hidden, enc_outputs, mask)
        inp = torch.cat([emb, ctx], dim=1)
        dec_hidden = self.gru(inp, dec_hidden)
        logits = self.out(torch.cat([dec_hidden, ctx], dim=1))
        return logits, dec_hidden


class Seq2Seq(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.encoder = Encoder(vocab_size, embed_dim, hidden_dim, num_layers, dropout)
        enc_dim = hidden_dim * 2
        self.decoder = Decoder(vocab_size, embed_dim, hidden_dim, enc_dim, dropout)
        self.hidden_dim = hidden_dim

    def forward(self, src, tgt, lengths, teacher_forcing_ratio: float = 0.5):
        # src, tgt: [B, T] long
        B, tgt_len = tgt.size(0), tgt.size(1)
        enc_outputs, dec_hidden = self.encoder(src, lengths)
        mask = src != 0
        logits_list = []
        dec_hidden = dec_hidden.squeeze(0)
        inp = tgt[:, 0]
        for t in range(1, tgt_len):
            logit, dec_hidden = self.decoder.forward_step(inp, dec_hidden, enc_outputs, mask)
            logits_list.append(logit)
            teacher = random.random() < teacher_forcing_ratio
            inp = tgt[:, t] if teacher else logit.argmax(dim=1)
        return torch.stack(logits_list, dim=1)

    @torch.no_grad()
    def generate(self, src: torch.Tensor, lengths: torch.Tensor, max_len: int, sos_id: int, eos_id: int):
        self.eval()
        enc_outputs, dec_hidden = self.encoder(src, lengths)
        dec_hidden = dec_hidden.squeeze(0)
        mask = src != 0
        B = src.size(0)
        inp = torch.full((B,), sos_id, device=src.device, dtype=torch.long)
        out_ids = []
        for _ in range(max_len):
            logit, dec_hidden = self.decoder.forward_step(inp, dec_hidden, enc_outputs, mask)
            nxt = logit.argmax(dim=1)
            out_ids.append(nxt)
            inp = nxt
            if (nxt == eos_id).all():
                break
        return torch.stack(out_ids, dim=1)
