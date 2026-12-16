"""Отдельный RankNet для фрагментов BiGRU. Запуск: python bigru_pairwise.py [--evaluate]"""


import json
import re
import numpy as np
import torch
from torch import nn
from bigru import VERTICALS
from bigru_ranker import make_features, neural_spans
from budget_ranker import context_record, explicit_budget, previous_pipeline


def encode(rows, records):
    """Сохраняем исходные строки. Числовые признаки обрабатываем отдельно."""
    texts, vectors, sizes = [], [], []
    for row, items in zip(rows, records, strict=True):
        msgs = json.loads(row["payload"])
        category = [row["vertical"] == name for name in VERTICALS]
        cues = {}
        texts.append([raw for raw, _ in items])
        sizes.append(len(items))
        for raw, x in items:
            # В make_features хранятся номер сообщения, длина и отступы фрагмента.
            j, a, b = int(x[16]), int(x[14]), int(x[13] - x[15])
            if msgs[j]["side"] or msgs[j]["text"][a:b] != raw:
                raise ValueError("Кэш BiGRU не соответствует текущим диалогам")
            _, _, flags = context_record(msgs, j, a, b)
            if raw not in cues:
                cues[raw] = explicit_budget(msgs, raw) if re.search(r"\d", raw) else False
            vectors.append([*x, *category, *flags, cues[raw]])
    matrix = np.asarray(vectors, dtype=np.float32)
    # Сжимаем длинные хвосты расстояний и логитов. Нулевые признаки остаются нулями.
    matrix = np.sign(matrix) * np.log1p(np.abs(matrix))
    return texts, torch.from_numpy(matrix), np.cumsum([0] + sizes)


def inference_records(rows, original, other, old, budget):
    inputs = [{"payload": r["payload"], "vertical": r["vertical"]} for r in rows]
    aux = old[2]
    spans = neural_spans(inputs, original, aux[0][0], other)
    base = make_features(inputs, original, aux, other, spans=spans)
    best, cuts = previous_pipeline(inputs, base, spans, old, budget)
    baseline = [raw if p >= cut else "NONE" for (p, raw), cut in zip(best, cuts)]
    return base, baseline


def network(size, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return nn.Sequential(nn.Linear(size, 64), nn.GELU(), nn.Dropout(0.1),
                         nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))


@torch.no_grad()
def candidate_scores(net, matrix):
    net.eval()
    return torch.cat([net(x) for x in matrix.split(8192)]).flatten().numpy()


def top_prices(values, data):
    texts, _, offsets = data
    best = []
    for i, items in enumerate(texts):
        if not items:
            best.append((-np.inf, "NONE"))
            continue
        local = values[offsets[i]:offsets[i+1]]
        k = local.argmax()
        best.append((float(local[k]), items[k]))
    return best


def rerank(baseline, best):
    return [s if old != "NONE" else "NONE" for old, (_, s) in zip(baseline, best)]
