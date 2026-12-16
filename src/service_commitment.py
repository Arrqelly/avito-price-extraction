"""Подтверждённое продавцом предложение покупателя, включая суммы прописью."""


import json
import re
from service_context_veto import ASK_TO_SELL, reason
from spelled_amounts import transform
from baseline import PRICE, numeric_value
from budget_ranker import MARKERS


BUYER = re.compile(r"(?:\bза\s*|\b(?:бюджет\w*|предлагаю|могу дать|готов\w* заплатить)"
                   r"\s*(?:до|в|около)?\s*[:=—-]?\s*)$", re.I)


ACCEPT = re.compile(r"\b(?:можно|да|соглас\w*|договорились|устраивает|подойд[её]т|"
                    r"сделаем|смогу|берусь|договоримся)\b", re.I)


NEGATIVE = re.compile(r"\b(?:не\s+(?:можно|смогу|соглас\w*|устраивает|подойд[её]т|"
                      r"сделаем|получится)|нельзя|дорого|откажусь)\b", re.I)


OUTSIDE_PRICE = re.compile(r"\b(?:наш[её]л[аи]?|у других|в другом месте|покупал[аи]?|"
                           r"заказывал[аи]?|уже купил[аи]?|мне предложили)\b", re.I)


def amounts(text, value, bare, dollar):
    projected = transform(text, allow_bare=False)
    for m in PRICE.finditer(projected.transformed):
        stated = numeric_value(m)
        if (m["currency"] == "$") != dollar:
            continue
        exact = stated == value
        implicit_scale = bare and 2 <= value <= 999 and stated == value * 1000
        if not (exact or implicit_scale):
            continue
        a, b = projected.boundaries[m.start()], projected.boundaries[m.end()]
        if a is not None and b is not None:
            yield a, b


def seller_agrees(row, raw, turn, start):
    m = PRICE.fullmatch(raw.strip())
    if not m or reason(row, raw):
        return False
    turns = json.loads(row["payload"])
    buyer_text = turns[turn]["text"]
    before = buyer_text[max(0, start-75):start]
    previous = next((msg["text"] for msg in reversed(turns[:turn]) if msg["side"]), "")
    if OUTSIDE_PRICE.search(before) or ASK_TO_SELL.search(previous):
        return False
    if not BUYER.search(before) and not (not before.strip() and MARKERS["ask_budget"].search(previous)):
        return False
    value = numeric_value(m)
    bare = not (m["scale"] or m["currency"])
    dollar = m["currency"] == "$"
    if any(any(amounts(msg["text"], value, bare, dollar)) for msg in turns[max(0, turn-6):turn] if msg["side"]):
        return False
    reply = next((msg["text"] for msg in turns[turn+1:turn+4] if msg["side"]), "")
    for a, b in amounts(reply, value, bare, dollar):
        clause = reply[max(0, a-24):b+26]
        if ACCEPT.search(clause) and not NEGATIVE.search(clause):
            return True
    return False


def proposals(data, records, base, rank, cat, cuts, prior):
    result = []
    for i, (row, choices, a, b, cut) in enumerate(zip(data, records, base["offsets"][:-1],
                                                     base["offsets"][1:], cuts, strict=True)):
        if not choices or prior[i] != "NONE":
            continue
        distance = float(cut - cat[a:b].max())
        if distance > 3.:
            continue
        raw, x = choices[int(rank[a:b].argmax())]
        if seller_agrees(row, raw, int(x[16]), int(x[14])):
            result.append((i, raw, distance))
    return result
