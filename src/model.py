"""Обучение, оценка и создание answer_v2.csv. Зависимость: scikit-learn."""


import csv
import json
import math
import re
from pathlib import Path
from baseline import PRICE, numeric_value


def read_csv(name):
    with Path(name).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def tokens(text):
    return re.findall(r"[а-яёa-z]+|\d+|[?!%:–-]", text.lower())


def add_context(features, prefix, words, limit):
    # Начала слов объединяют часть словоформ: «заберу», «заберёте».
    for i, word in enumerate(words[:limit]):
        stem = "#" if word.isdigit() else word[:5]
        features[f"{prefix}={stem}"] = 1
        if i < 2:
            features[f"{prefix}{i}={stem}"] = 1


def price_spans(text, word_pattern):
    numbers = list(PRICE.finditer(text))
    spans = [(m, numeric_value(m)) for m in numbers]
    for m in word_pattern.finditer(text):
        if not any(n.start() < m.end() and m.start() < n.end() for n in numbers):
            spans.append((m, 0))
    return spans


def candidates(row, word_pattern):
    messages = json.loads(row["payload"])
    texts = [re.sub(r"<[^>]+>", "◇", m["text"]) for m in messages]
    found = []
    for i, (message, text) in enumerate(zip(messages, texts)):
        if message["side"]:
            continue
        for match, value in price_spans(text, word_pattern):
            left = tokens(text[:match.start()])[::-1]
            right = tokens(text[match.end():])
            raw = match.group()
            shape = re.sub(r"\d+", "#", raw.lower())
            features = {
                "vertical": row["vertical"],
                "shape": shape,
                "digits": str(sum(c.isdigit() for c in raw)),
                "log_value": math.log10(1 + value),
                "round": raw.rstrip().endswith("0"),
                "first_message": i == 0,
                "short_message": len(text.split()) <= 3,
                "left_length": math.log1p(len(left)),
                "right_length": math.log1p(len(right)),
                "message_count": math.log1p(len(messages)),
            }
            add_context(features, "before", left, 12)
            add_context(features, "after", right, 12)
            for j, prefix in [(i - 1, "prev"), (i + 1, "next")]:
                if 0 <= j < len(texts):
                    role = "seller" if messages[j]["side"] else "buyer"
                    add_context(features, prefix + role, tokens(texts[j]), 16)
            found.append((raw, value, features))
    highest = max((value for _, value, _ in found), default=0)
    for raw, value, features in found:
        features["largest"] = value == highest
        features["candidate_count"] = math.log1p(len(found))
        yield raw, features


def feature_rows(rows, pattern, index):
    for i, row in enumerate(rows):
        for raw, features in candidates(row, pattern):
            index.append((i, raw))
            yield features
