"""Общая оценка экспериментов на исходных CSV."""


import csv
import json
from collections import Counter
from statistics import mean
from bigru import VERTICALS


def write_csv(path, details):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    temp.replace(path)


def predictions(path, data, answers):
    details = []
    for row, answer in zip(data, answers, strict=True):
        entry = dict(chat_id=row["chat_id"], target_price=answer)
        if not answer or answer != answer.strip():
            raise ValueError(f"Invalid output for {row['chat_id']}: {answer!r}")
        if answer != "NONE" and not any(not msg["side"] and answer in msg["text"] for msg in json.loads(row["payload"])):
            raise ValueError(f"Output does not occur in the buyer's messages: {row['chat_id']}")
        details.append(entry)
    assert len({r["chat_id"] for r in details}) == len(data)
    write_csv(path, details)


def evaluate(data, answers):
    counts = {v: Counter() for v in VERTICALS}
    for row, price in zip(data, answers, strict=True):
        y = row["target"]
        counts[row["vertical"]]["gold"] += y != "NONE"
        counts[row["vertical"]]["prices"] += price != "NONE"
        if y == price != "NONE":
            counts[row["vertical"]]["exact"] += 1
        elif y == "NONE" and price != "NONE":
            counts[row["vertical"]]["extra"] += 1
        elif y != "NONE" and price == "NONE":
            counts[row["vertical"]]["missed"] += 1
        elif y != price:
            counts[row["vertical"]]["wrong"] += 1
    result = {}
    for v, c in counts.items():
        result[v] = dict(f1=2 * c["exact"] / max(1, c["gold"] + c["prices"]),
                         **{key: c[key] for key in ("exact", "extra", "missed", "wrong", "prices", "gold")})
    return result


def macro(metrics):
    return mean(metrics[v]["f1"] for v in VERTICALS)
