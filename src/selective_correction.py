"""Модель решения о замене ответа на ограниченное число альтернатив."""


import json
import math
import numpy as np
from shared import outputs
from common import VERTICALS
from groups import key
from baseline import PRICE
from budget_ranker import context_record
from intent_labels import CLASSES, intent


def proposals(data, records, base, rank, cat, cuts):
    offsets = base["offsets"]
    features, types, choices = [], [], []
    n_flags = len(context_record([{"text": "", "side": False}], 0, 0, 0)[2])
    for i, (row, items) in enumerate(zip(data, records, strict=True)):
        a, b = offsets[i:i + 2]
        first, second = rank[a:b], cat[a:b]
        cat_best = float(second.max()) if len(second) else -20.
        rank_best = float(first.max()) if len(first) else -20.
        open_gate = cat_best >= cuts[i]
        primary = int(first.argmax()) if open_gate and len(first) else -1
        cat_candidate = int(second.argmax()) if len(second) else -1
        by_rank = np.argsort(first)[-3:][::-1].tolist()
        by_cat = np.argsort(second)[-2:][::-1].tolist()
        order = list(dict.fromkeys([primary, -1, *by_rank, *by_cat]))
        raw_choices = []
        exacts = set()
        chat = json.loads(row["payload"])
        primary_raw = items[primary][0] if primary >= 0 else "NONE"
        raw_c = items[cat_candidate][0] if cat_candidate >= 0 else "NONE"
        for j in order:
            raw = "NONE" if j < 0 else items[j][0]
            if raw in exacts:
                continue
            exacts.add(raw)
            typ = "keep" if not raw_choices else "veto" if raw == "NONE" else "rescue" if primary < 0 else "switch"
            global_flags = [open_gate, cat_best - cuts[i], rank_best, raw == raw_c, raw == primary_raw,
                            math.log1p(len(items)), *[row["vertical"] == v for v in VERTICALS],
                            typ == "keep", typ == "veto", typ == "rescue", typ == "switch"]
            if j < 0:
                local = [0.] * (16 + len(CLASSES) + n_flags)
            else:
                _, x = items[j]
                t, start = int(x[16]), int(x[14])
                text = chat[t]["text"]
                role = intent(text, start, start + len(raw))
                flags = context_record(chat, t, start, start + len(raw))[2]
                local = [first[j], second[j] - cuts[i], first[j] - rank_best, second[j] - cat_best,
                         x[0], x[3], x[5], x[6], x[17], x[18], x[29], x[30],
                         bool(PRICE.fullmatch(raw.strip(" ."))), key(raw, "amount") == key(primary_raw, "amount"),
                         sum(x[0] == raw for x in items), t / max(1, len(chat)),
                         *[role == k for k in CLASSES], *flags]
            features.append([*global_flags, *local])
            types.append(typ)
            raw_choices.append((j, raw))
        choices.append(raw_choices)
    assert len({len(f) for f in features}) == 1
    ends = np.r_[0, np.cumsum([len(x) for x in choices])]
    return np.asarray(features, dtype=np.float32), ends, choices, types


def probabilities(model, data, mode):
    if mode == "linear":
        return model.predict_proba(data)[:, 1]
    return model.predict_proba(data, thread_count=3)[:, 1]


def choose(pack, p, reference, threshold, scope):
    _, ends, choices, types = pack
    output = []
    for old, options, a, b in zip(reference, choices, ends[:-1], ends[1:], strict=True):
        best = int(p[a:b].argmax())
        j, raw = options[best]
        typ = types[a + best]
        if typ == "keep" or p[a + best] - p[a] < threshold:
            output.append((old, -2))
        elif scope == "switch" and (typ != "switch" or old == "NONE" or raw == "NONE"):
            output.append((old, -2))
        elif typ == "rescue" and not PRICE.fullmatch(raw.strip(" .")):
            output.append((old, -2))
        else:
            output.append((raw, j))
    return output


def apply(data, records, pack, p, reference, threshold, scope):
    revised = choose(pack, p, reference, threshold, scope)
    filtered = outputs(data, records, [j for _, j in revised])
    result = []
    for old, (raw, j), predicted in zip(reference, revised, filtered, strict=True):
        if j == -2:
            result.append(raw)
        elif scope == "switch" and predicted == "NONE":
            result.append(old)
        else:
            result.append(predicted)
    return result
