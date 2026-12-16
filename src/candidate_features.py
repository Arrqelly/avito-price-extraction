"""Признаки кандидатов BiGRU для моделей оценки цены."""


import json
import numpy as np
import budget_ranker as budget


BASE_SIZE = 32


def candidates(rows, records):
    words = [[raw for raw, _ in items] for items in records]
    offsets = np.r_[0, np.cumsum([len(items) for items in records])]
    base = np.asarray([x for items in records for _, x in items], dtype=np.float32)
    assert base.shape == (offsets[-1], BASE_SIZE)
    # Две оценки контекста, контекстные флаги и признак явного бюджета для услуг.
    flag_count = len(budget.context_record([{"text": "", "side": False}], 0, 0, 0)[2])
    extra = np.zeros((len(base), 2 + flag_count + 1), dtype=np.float32)
    text_indices, texts = [], []
    for i, (row, items) in enumerate(zip(rows, records, strict=True)):
        msgs = json.loads(row["payload"])
        service = row["vertical"] == "Services"
        cues = {}
        for k, (raw, x) in enumerate(items, offsets[i]):
            if service:
                if raw not in cues:
                    cues[raw] = budget.explicit_budget(msgs, raw)
                extra[k, -1] = cues[raw]
                continue
            j, a = int(x[16]), int(x[14])
            got, context, flags = budget.context_record(msgs, j, a, a + len(raw))
            assert got == raw and not msgs[j]["side"]
            text_indices.append(k)
            texts.append(f"{row['vertical']} {context}")
            extra[k, 2:-1] = flags
    return words, offsets, base, extra, text_indices, texts


def add_context(rows, offsets, extra, logits):
    for i, row in enumerate(rows):
        if row["vertical"] == "Services" or offsets[i] == offsets[i + 1]:
            continue
        chunk = slice(offsets[i], offsets[i + 1])
        scores = logits[chunk]
        extra[chunk, 0] = scores
        extra[chunk, 1] = scores.max() - scores


def inference_features(rows, records, *, context):
    words, offsets, base, extra, indices, texts = candidates(rows, records)
    logits = np.zeros(len(base), dtype=np.float32)
    if texts:
        logits[indices] = context.decision_function(texts)
    add_context(rows, offsets, extra, logits)
    return words, offsets, np.column_stack((base, extra))
