"""Выбор точной границы для уже выбранной последовательности цифр."""


import json
import re
import numpy as np
from scipy import sparse
from baseline import PRICE
from budget_ranker import normalize


SUFFIX_TOKENS = re.compile(r"[а-яёa-z]+|[₽$./+%]", re.I)


PLACEHOLDER = re.compile(r"<[^>]+>")


MONEY_SCALE = re.compile(r"(?<![а-яa-z])(?:тыс\w*|тыщ\w*|млн|миллион\w*|лям\w*|тр|[ткk])(?![а-яa-z])", re.I)


MONEY_CURRENCY = re.compile(r"[₽$]|(?<![а-яa-z])(?:руб\w*|р)(?![а-яa-z])", re.I)


def digits(raw):
    return re.sub(r"\D", "", raw)


def suffix(raw):
    return re.sub(r"\s+", " ", re.sub(r"^.*\d", "", raw, flags=re.S)).strip().casefold()


def options(row, source):
    anchor = digits(source)
    if not anchor:
        return []
    chat = json.loads(row["payload"])
    records = []
    for msg in chat:
        if msg["side"]:
            continue
        text = msg["text"]
        blocked = [m.span() for m in PLACEHOLDER.finditer(text)]
        for m in PRICE.finditer(text):
            a, end_num = m.span("number")
            if digits(m["number"]) != anchor or any(a < hi and lo < end_num for lo, hi in blocked):
                continue
            ends = {end_num, m.end()}
            tail = text[end_num:end_num + 20]
            end = 0
            for k, token in enumerate(SUFFIX_TOKENS.finditer(tail)):
                if k >= 4 or tail[end:token.start()].strip():
                    break
                ends.add(end_num + token.end())
                end = token.end()
            if text.startswith(source, a) and digits(source) == anchor:
                ends.add(a + len(source))
            for b in sorted(ends):
                raw = text[a:b].rstrip()
                b = a + len(raw)
                before, after = normalize(text[max(0, a - 42):a]), normalize(text[b:b + 54])
                unit = suffix(raw)
                features = {"vertical": row["vertical"], "suffix": unit, "next": after.split(" ", 1)[0],
                            "next_char": text[b:b + 1], "end_char": raw[-1], "length": len(raw),
                            "unit_length": len(unit), "money_regex": bool(PRICE.fullmatch(raw)),
                            "digits": len(anchor), "space_before_unit": text[end_num:end_num + 1].isspace(),
                            "money_prefix": bool(PRICE.match(raw)), "end_of_turn": not text[b:].strip()}
                records.append((raw, f"{row['vertical']} {before} # {unit} | {after}", features))
    return records


def candidates_score(model, all_rows):
    vec, dic, clf = model
    all_records = [z for records in all_rows for z in records]
    text = [r[1] for r in all_records]
    features = [r[2] for r in all_records]
    if not text:
        return [{} for _ in all_rows]
    x = sparse.hstack((vec.transform(text), dic.transform(features)), format="csr")
    scores = iter(clf.decision_function(x))
    results = []
    for records in all_rows:
        score = {}
        for raw, _, _ in records:
            score[raw] = max(score.get(raw, -np.inf), next(scores))
        results.append(score)
    return results


def keeps_money(old, new):
    return all(not p.search(old) or bool(p.search(new)) for p in (MONEY_SCALE, MONEY_CURRENCY))


def update(old, scores, cut, allowed, preserve_money=False):
    before = scores.get(old)
    if before is None:
        return old
    keep = {raw: z for raw, z in scores.items() if (raw == old or allowed is None or suffix(raw) in allowed)
            and (not preserve_money or keeps_money(old, raw))}
    best = max(keep, key=keep.__getitem__)
    if keep[best] - before < cut:
        return old
    return best
