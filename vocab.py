from __future__ import annotations

import json
from collections import Counter
from operator import itemgetter
from pathlib import Path


PAD, UNK, SOS, EOS = "<pad>", "<unk>", "<sos>", "<eos>"
SPECIAL = [PAD, UNK, SOS, EOS]
DIR_EN_RU, DIR_RU_EN = "<2ru>", "<2en>"


def tokenize(text: str) -> list[str]:
    t = text.strip().lower()
    for p in ".,!?;:":
        t = t.replace(p, f" {p} ")
    return [w for w in t.split() if w]


class Vocabulary:
    def __init__(self, word2idx: dict[str, int], idx2word: list[str]):
        self.word2idx = word2idx
        self.idx2word = idx2word

    @property
    def size(self) -> int:
        return len(self.idx2word)

    def encode(self, tokens: list[str], add_sos_eos: bool = True) -> list[int]:
        w = self.word2idx
        unk = itemgetter(UNK)(w)
        ids = [w.get(t, unk) for t in tokens]
        if add_sos_eos:
            ids = [itemgetter(SOS)(w)] + ids + [itemgetter(EOS)(w)]
        return ids

    def encode_flat(self, tokens: list[str], with_eos: bool = True) -> list[int]:
        """Encoder side: raw token ids + optional EOS (no SOS)."""
        w = self.word2idx
        unk = itemgetter(UNK)(w)
        ids = [w.get(t, unk) for t in tokens]
        if with_eos:
            ids.append(itemgetter(EOS)(w))
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        out = []
        w = self.word2idx
        skip = {itemgetter(SOS)(w), itemgetter(EOS)(w), itemgetter(PAD)(w)}
        unk_i = itemgetter(UNK)(w)
        if skip_special:
            for i in ids:
                if i in skip or i == unk_i:
                    continue
                out.append(self.idx2word[i])
        else:
            out = [self.idx2word[i] for i in ids]
        return " ".join(out)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.write_text(
            json.dumps({"word2idx": self.word2idx, "idx2word": self.idx2word}, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> Vocabulary:
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["word2idx"], data["idx2word"])

    @classmethod
    def build(cls, texts: list[list[str]]) -> Vocabulary:
        words: set[str] = set()
        for toks in texts:
            words.update(toks)
        idx2word = SPECIAL + [DIR_EN_RU, DIR_RU_EN] + sorted(words)
        word2idx = {w: i for i, w in enumerate(idx2word)}
        return cls(word2idx, idx2word)

    @classmethod
    def build_from_freq(cls, counter: Counter[str], max_vocab: int) -> Vocabulary:
        """Top frequent words (excluding specials); max_vocab = total size including specials + dirs."""
        blocked = set(SPECIAL) | {DIR_EN_RU, DIR_RU_EN}
        ranked = [w for w, _ in counter.most_common() if w not in blocked]
        cap = max(0, max_vocab - len(SPECIAL) - 2)
        chosen = ranked[:cap]
        idx2word = SPECIAL + [DIR_EN_RU, DIR_RU_EN] + chosen
        word2idx = {w: i for i, w in enumerate(idx2word)}
        return cls(word2idx, idx2word)
