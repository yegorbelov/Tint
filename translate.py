from __future__ import annotations

import argparse
from operator import itemgetter
from pathlib import Path

import torch

from model import Seq2Seq
from vocab import DIR_EN_RU, DIR_RU_EN, EOS, SOS, Vocabulary, tokenize


def load_model(ckpt_dir: Path, device: torch.device) -> tuple[Seq2Seq, Vocabulary]:
    ckpt_path = ckpt_dir / "best.pt"
    if not ckpt_path.is_file():
        ckpt_path = ckpt_dir / "last.pt"
    try:
        data = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        data = torch.load(ckpt_path, map_location=device)
    cfg = data["config"]
    vocab = Vocabulary.load(ckpt_dir / "vocab.json")
    model = Seq2Seq(
        cfg["vocab_size"],
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
    ).to(device)
    model.load_state_dict(data["model_state"])
    model.eval()
    return model, vocab


def translate_line(
    model: Seq2Seq,
    vocab: Vocabulary,
    text: str,
    to_ru: bool,
    device: torch.device,
    max_len: int = 64,
) -> str:
    toks = tokenize(text)
    tag = DIR_EN_RU if to_ru else DIR_RU_EN
    src_ids = vocab.encode_flat([tag] + toks, with_eos=True)
    w = vocab.word2idx
    sos_id = itemgetter(SOS)(w)
    eos_id = itemgetter(EOS)(w)

    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    lengths = torch.tensor([len(src_ids)], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model.generate(src, lengths, max_len=max_len, sos_id=sos_id, eos_id=eos_id)
    ids = out[0].tolist()
    # trim at first EOS
    if eos_id in ids:
        ids = ids[: ids.index(eos_id)]
    return vocab.decode(ids, skip_special=True)


def main():
    ap = argparse.ArgumentParser(description="Translate with trained mini model (EN↔RU)")
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints"))
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("text", nargs="*", help="Sentence to translate (default: demo phrases)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab = load_model(args.checkpoint, device)

    demos = [
        ("en2ru", "Hello, how are you?"),
        ("ru2en", "я учу русский"),
    ]
    if args.text:
        # user passes one string: join words
        line = " ".join(args.text)
        # heuristic: cyrillic -> ru2en
        to_ru = not any("\u0400" <= c <= "\u04ff" for c in line)
        label = "en→ru" if to_ru else "ru→en"
        out = translate_line(model, vocab, line, to_ru, device, args.max_len)
        print(f"[{label}] {out}")
        return

    for direction, phrase in demos:
        to_ru = direction == "en2ru"
        out = translate_line(model, vocab, phrase, to_ru, device, args.max_len)
        print(f"{direction}: {phrase!r} -> {out!r}")


if __name__ == "__main__":
    main()
