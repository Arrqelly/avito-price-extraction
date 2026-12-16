"""Поиск границ цены с помощью BiGRU. Запуск из каталога с CSV: python bigru.py"""


import json
import re
from collections import defaultdict
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn


TOKEN = re.compile(r"<[^>]+>|\d+|[^\W\d_]+|[^\s]")


VERTICALS = ["Goods", "Transport", "Realty", "Services"]


WINDOW, CONTEXT, MAX_SPAN = 48, 8, 10


BATCH, SEED = 160, 42


def token_key(s):
    if s.startswith("<"):
        return "<placeholder>"
    if s.isdecimal():
        return f"<num:{min(len(s), 8)}:{s.endswith('0')}>"
    return s.lower().replace("ё", "е")[:6]


@dataclass
class Window:
    ids: list
    category: int
    buyer_start: int
    offsets: list
    targets: list
    row: int
    text: str
    message_index: int = 0


def make_windows(rows, vocab, training=False):
    windows = []
    for row_id, row in enumerate(rows):
        msgs = json.loads(row["payload"])
        tokens = [list(TOKEN.finditer(m["text"])) for m in msgs]
        category = VERTICALS.index(row["vertical"])
        for j, msg in enumerate(msgs):
            if msg["side"]:
                continue
            text = msg["text"]
            left, right = [], []
            if j:
                left = [token_key(t.group()) for t in tokens[j-1][-CONTEXT:]]
                left.append("<prev_seller>" if msgs[j-1]["side"] else "<prev_buyer>")
            if j+1 < len(msgs):
                right = ["<next_seller>" if msgs[j+1]["side"] else "<next_buyer>"]
                right.extend(token_key(t.group()) for t in tokens[j+1][:CONTEXT])
            gold = row.get("target", "NONE")
            for start in range(0, len(tokens[j]), WINDOW - MAX_SPAN + 1):
                part = tokens[j][start:start+WINDOW]
                offsets = [m.span() for m in part]
                keys = left + [token_key(m.group()) for m in part] + right
                if training:
                    for key in keys:
                        if key not in vocab:
                            vocab[key] = len(vocab)
                ids = [vocab.get(key, 1) for key in keys]
                targets = []
                if gold != "NONE":
                    ends = {end: k for k, (_, end) in enumerate(offsets)}
                    for k, (begin, _) in enumerate(offsets):
                        last = ends.get(begin + len(gold))
                        if last is not None and last - k < MAX_SPAN and text.startswith(gold, begin):
                            targets.append((len(left) + k, last - k))
                windows.append(Window(ids, category, len(left), offsets, targets, row_id, text, j))
                if start + WINDOW >= len(tokens[j]):
                    break
    return windows


class PriceBiGRU(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.word = nn.Embedding(vocab_size, 48, padding_idx=0)
        self.category = nn.Embedding(len(VERTICALS), 6)
        self.encoder = nn.GRU(55, 40, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.2)
        self.boundaries = nn.Linear(80, 2)

    def encode(self, words, categories, buyer):
        embedded = self.dropout(self.word(words))
        category = self.category(categories)[:, None].expand(-1, words.size(1), -1)
        x = torch.cat([embedded, category, buyer.unsqueeze(-1)], dim=2)
        hidden, _ = self.encoder(x)
        return hidden

    def span_logits(self, hidden, buyer):
        starts, ends = self.boundaries(self.dropout(hidden)).unbind(dim=-1)
        # Каждый старт сочетаем с ближайшими MAX_SPAN концами в той же реплике.
        ends = ends.masked_fill(~buyer, -1e4)
        ends = nn.functional.pad(ends, (0, MAX_SPAN-1), value=-1e4)
        return (starts[:, :, None] + ends.unfold(1, MAX_SPAN, 1)).masked_fill(~buyer[:, :, None], -1e4)

    def forward(self, words, categories, buyer):
        return self.span_logits(self.encode(words, categories, buyer), buyer)


def batches(windows, shuffle):
    # Группировка по длине экономит вычисления на дополнении коротких реплик.
    order = np.random.permutation(len(windows)) if shuffle else range(len(windows))
    buckets = defaultdict(list)
    for i in order:
        buckets[(len(windows[i].ids) - 1) // 8].append(i)
    chunks = [ids[i:i+BATCH] for ids in buckets.values() for i in range(0, len(ids), BATCH)]
    if shuffle:
        np.random.shuffle(chunks)
    for chunk in chunks:
        group = [windows[i] for i in chunk]
        width = ((len(group[0].ids) + 7) // 8) * 8
        ids = np.zeros((len(group), width), dtype=np.int64)
        buyer = np.zeros_like(ids, dtype=bool)
        for i, w in enumerate(group):
            ids[i, :len(w.ids)] = w.ids
            buyer[i, w.buyer_start:w.buyer_start + len(w.offsets)] = True
        yield group, torch.from_numpy(ids), torch.tensor([w.category for w in group]), torch.from_numpy(buyer)
