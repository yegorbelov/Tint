from __future__ import annotations

import argparse
import random
from collections import Counter
from operator import itemgetter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import Seq2Seq
from vocab import DIR_EN_RU, DIR_RU_EN, PAD, Vocabulary, tokenize


def load_pairs(path: Path) -> list[tuple[str, str]]:
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            continue
        pairs.append((parts[0].strip(), parts[1].strip()))
    return pairs


def line_byte_offsets(path: Path) -> list[int]:
    """Start byte offset of each line (newline-separated)."""
    offsets: list[int] = []
    with open(path, "rb") as f:
        o = 0
        while True:
            line = f.readline()
            if not line:
                break
            offsets.append(o)
            o += len(line)
    return offsets


def count_tokens_moses(
    en_path: Path,
    ru_path: Path,
    offsets_en: list[int],
    offsets_ru: list[int],
    n_pairs: int,
) -> Counter[str]:
    c: Counter[str] = Counter()
    with open(en_path, "rb") as fe, open(ru_path, "rb") as fr:
        for i in tqdm(range(n_pairs), desc="vocab", leave=False):
            fe.seek(offsets_en[i])
            fr.seek(offsets_ru[i])
            el = fe.readline().decode("utf-8", errors="replace").strip("\r\n")
            rl = fr.readline().decode("utf-8", errors="replace").strip("\r\n")
            if not el or not rl:
                continue
            c.update(tokenize(el))
            c.update(tokenize(rl))
    return c


class TranslationDataset(Dataset):
    """Small in-memory dataset (tab-separated file)."""

    def __init__(self, pairs: list[tuple[str, str]], vocab: Vocabulary):
        self.examples: list[tuple[list[int], list[int]]] = []
        for en, ru in pairs:
            en_t, ru_t = tokenize(en), tokenize(ru)
            src1 = vocab.encode_flat([DIR_EN_RU] + en_t, with_eos=True)
            tgt1 = vocab.encode(ru_t, add_sos_eos=True)
            self.examples.append((src1, tgt1))
            src2 = vocab.encode_flat([DIR_RU_EN] + ru_t, with_eos=True)
            tgt2 = vocab.encode(en_t, add_sos_eos=True)
            self.examples.append((src2, tgt2))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, i: int) -> tuple[list[int], list[int]]:
        return self.examples[i]


class ParallelLinesDataset(Dataset):
    """Moses-style parallel files; random access by line index. Use num_workers=0."""

    def __init__(
        self,
        en_path: Path,
        ru_path: Path,
        vocab: Vocabulary,
        offsets_en: list[int],
        offsets_ru: list[int],
        n_pairs: int,
    ):
        self.vocab = vocab
        self.offsets_en = offsets_en
        self.offsets_ru = offsets_ru
        self.n_pairs = n_pairs
        self._en_f = open(en_path, "rb")
        self._ru_f = open(ru_path, "rb")

    def close(self) -> None:
        self._en_f.close()
        self._ru_f.close()

    def __len__(self) -> int:
        return self.n_pairs * 2

    def _line(self, side: str, idx: int) -> str:
        if side == "en":
            self._en_f.seek(self.offsets_en[idx])
            return self._en_f.readline().decode("utf-8", errors="replace").strip("\r\n")
        self._ru_f.seek(self.offsets_ru[idx])
        return self._ru_f.readline().decode("utf-8", errors="replace").strip("\r\n")

    def __getitem__(self, i: int) -> tuple[list[int], list[int]]:
        pair_i = i // 2
        en_line = self._line("en", pair_i)
        ru_line = self._line("ru", pair_i)
        en_t, ru_t = tokenize(en_line), tokenize(ru_line)
        if i % 2 == 0:
            src = self.vocab.encode_flat([DIR_EN_RU] + en_t, with_eos=True)
            tgt = self.vocab.encode(ru_t, add_sos_eos=True)
        else:
            src = self.vocab.encode_flat([DIR_RU_EN] + ru_t, with_eos=True)
            tgt = self.vocab.encode(en_t, add_sos_eos=True)
        return src, tgt


def collate(batch, pad_id: int):
    src_lens = [len(x[0]) for x in batch]
    tgt_lens = [len(x[1]) for x in batch]
    max_src, max_tgt = max(src_lens), max(tgt_lens)
    B = len(batch)
    src = torch.full((B, max_src), pad_id, dtype=torch.long)
    tgt = torch.full((B, max_tgt), pad_id, dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        tgt[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    lengths = torch.tensor(src_lens, dtype=torch.long)
    return src, tgt, lengths


def train_epoch(model, loader, opt, criterion, device, pad_id, teacher_ratio: float):
    model.train()
    total_loss = 0.0
    n = 0
    for src, tgt, lengths in tqdm(loader, desc="train", leave=False):
        src, tgt, lengths = src.to(device), tgt.to(device), lengths.to(device)
        opt.zero_grad()
        logits = model(src, tgt, lengths, teacher_forcing_ratio=teacher_ratio)
        out_dim = logits.size(-1)
        loss = criterion(logits.reshape(-1, out_dim), tgt[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item() * src.size(0)
        n += src.size(0)
    return total_loss / max(n, 1)


def main():
    ap = argparse.ArgumentParser(description="Train mini EN↔RU seq2seq model")
    ap.add_argument("--data", type=Path, default=None, help="Tab-separated pairs (small); if omitted, use --en/--ru")
    ap.add_argument("--en", type=Path, default=Path("data/en.en-ru.en"))
    ap.add_argument("--ru", type=Path, default=Path("data/ru.en-ru.ru"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--embed", type=int, default=128)
    ap.add_argument("--max-vocab", type=int, default=32000)
    ap.add_argument("--limit-pairs", type=int, default=None, help="Use only first N aligned pairs (debug / faster)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    use_tab = args.data is not None
    if not use_tab and args.en.is_file() and args.ru.is_file():
        use_moses = True
    elif not use_tab:
        use_tab = True
        args.data = Path("data/pairs.txt")
        use_moses = False
    else:
        use_moses = False

    if use_moses:
        offsets_en = line_byte_offsets(args.en)
        offsets_ru = line_byte_offsets(args.ru)
        if len(offsets_en) != len(offsets_ru):
            raise SystemExit(
                f"Line count mismatch: {args.en} ({len(offsets_en)}) vs {args.ru} ({len(offsets_ru)})"
            )
        n_pairs = len(offsets_en)
        if args.limit_pairs is not None:
            n_pairs = min(n_pairs, args.limit_pairs)
        print(f"Moses corpus: {n_pairs} pairs → {n_pairs * 2} training examples (en↔ru)")
        word_freq = count_tokens_moses(args.en, args.ru, offsets_en, offsets_ru, n_pairs)
        vocab = Vocabulary.build_from_freq(word_freq, max_vocab=args.max_vocab)
        print(f"Vocabulary size: {vocab.size}")
        ds = ParallelLinesDataset(
            args.en, args.ru, vocab, offsets_en, offsets_ru, n_pairs
        )
        num_workers = 0
    else:
        assert args.data is not None
        pairs = load_pairs(args.data)
        if not pairs:
            raise SystemExit(f"No pairs in {args.data}")
        all_tokens = []
        for en, ru in pairs:
            all_tokens.append(tokenize(en))
            all_tokens.append(tokenize(ru))
        vocab = Vocabulary.build(all_tokens)
        ds = TranslationDataset(pairs, vocab)
        num_workers = 0

    pad_id = itemgetter(PAD)(vocab.word2idx)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=lambda b: collate(b, pad_id),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Seq2Seq(vocab.size, embed_dim=args.embed, hidden_dim=args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = args.out_dir / "vocab.json"
    vocab.save(vocab_path)

    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        tf = max(0.3, 1.0 - epoch / args.epochs)
        loss = train_epoch(model, loader, opt, criterion, device, pad_id, teacher_ratio=tf)
        print(f"epoch {epoch:3d}  loss={loss:.4f}  teacher={tf:.2f}")
        if loss < best_loss:
            best_loss = loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "vocab_size": vocab.size,
                        "embed_dim": args.embed,
                        "hidden_dim": args.hidden,
                    },
                },
                args.out_dir / "best.pt",
            )

    torch.save(
        {
            "model_state": model.state_dict(),
            "config": {
                "vocab_size": vocab.size,
                "embed_dim": args.embed,
                "hidden_dim": args.hidden,
            },
        },
        args.out_dir / "last.pt",
    )
    if use_moses:
        ds.close()
    print(f"Saved vocab to {vocab_path}")
    print(f"Best checkpoint: {args.out_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
