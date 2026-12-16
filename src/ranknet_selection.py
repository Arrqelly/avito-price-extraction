"""Выбор суммы поверх BiGRU и CatBoost. Обучение и подбор на train.csv."""


import json
from pathlib import Path
import numpy as np
from baseline import PRICE
from runtime import WEIGHTS


QUESTION_POLICY = WEIGHTS / "ranknet_question_policy.pt"


def amount_questions(rows, records):
    flags = []
    for row, items in zip(rows, records, strict=True):
        questions = set()
        if row["vertical"] == "Services":
            for j, msg in enumerate(json.loads(row["payload"])):
                raw = msg["text"].strip()
                if not msg["side"] and raw.endswith("?") and PRICE.fullmatch(raw[:-1].strip()):
                    questions.add(j)
        flags.extend(int(x[16]) in questions for _, x in items)
    return np.asarray(flags, dtype=np.float32)
