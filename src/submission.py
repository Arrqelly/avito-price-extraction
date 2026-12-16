"""Воспроизводимое извлечение цены с проверкой записи суммы и границ."""


import json
import joblib
import torch
from boundaries import candidates_score, options, update
from explicit_amount import expand
from technical import best_roles
import regularized_ranknet as ranknet
from ranknet_discount_experiment import answers
from ranknet_nonprice_experiment import POLICY
from runtime import WEIGHTS


def load_models():
    return {
        "original": torch.load(WEIGHTS / "bigru.pt", map_location="cpu", weights_only=True),
        "context": torch.load(WEIGHTS / "bigru_context.pt", map_location="cpu", weights_only=True),
        "ranker": joblib.load(WEIGHTS / "bigru_ranker.joblib"),
        "budget": joblib.load(WEIGHTS / "budget_ranker.joblib"),
        "ranknet": torch.load(WEIGHTS / ranknet.MODEL.name, map_location="cpu", weights_only=True)["layer10"][44],
        "boundaries": joblib.load(WEIGHTS / "boundaries.joblib"),
        "corrector": joblib.load(WEIGHTS / "selective_correction.joblib")["model"],
    }


def reference(data, records, scores, cat, offsets, encoded, formatting):
    enabled = json.loads(POLICY.read_text(encoding="utf-8"))["enabled"]
    base = answers(data, records, encoded, scores, cat, enabled)
    groups = candidates_score(formatting["model"], [options(r, p) for r, p in zip(data, base, strict=True)])
    explicit = json.loads((WEIGHTS / "explicit_amount_policy.json").read_text(encoding="utf-8"))
    tech = json.loads((WEIGHTS / "technical_policy.json").read_text(encoding="utf-8"))
    roles = best_roles(data, records, scores, offsets)
    result = []
    for row, raw, (_, role), related in zip(data, base, roles, groups, strict=True):
        vertical = row["vertical"]
        if role and role in tech[vertical]:
            result.append("NONE")
            continue
        mode = explicit.get(vertical)
        full = expand(row, raw, mode) if mode else raw
        if full != raw:
            result.append(full)
            continue
        result.append(update(raw, related, formatting["cuts"]["preserve_money"], formatting["suffixes"], preserve_money=True))
    return result
