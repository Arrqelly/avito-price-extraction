"""Данные и контроль для второй серии экспериментов."""


import json
import numpy as np
from scipy.special import logit
from ranknet_nonprice_experiment import KINDS, POLICY, number_role


def cat_logits(data, pack, context_model, service_model, boost):
    x = pack["matrix"]
    category = np.repeat([row["vertical"] == "Services" for row in data], np.diff(pack["offsets"]))
    z = np.zeros(len(x), dtype=np.float32)
    if category.any():
        z[category] = logit(service_model.predict_proba(x[category, :32], thread_count=3)[:, 1]) + boost * x[category, -1]
    if (~category).any():
        z[~category] = logit(context_model.predict_proba(x[~category, :-1], thread_count=3)[:, 1])
    return z


def outputs(data, records, top, baseline=None):
    enabled = json.loads(POLICY.read_text(encoding="utf-8"))["enabled"]
    result = []
    for i, (row, items, choice) in enumerate(zip(data, records, top, strict=True)):
        if choice < 0 or (baseline is not None and baseline[i] == "NONE"):
            result.append("NONE")
            continue
        raw, x = items[choice]
        if row["vertical"] == "Services":
            j, a = int(x[16]), int(x[14])
            chat = json.loads(row["payload"])
            role = number_role(chat[j]["text"], a, a + len(raw))
            if KINDS.get(role) in enabled:
                raw = "NONE"
        result.append(raw)
    return result
