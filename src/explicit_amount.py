"""Выбирает полную запись из предложения покупателя при повторе суммы."""


import json
import re
from baseline import PRICE, numeric_value
from ranknet_nonprice_experiment import number_role


OFFER = re.compile(r"\b(?:готов\w*\s+(?:предложить|заплатить|дать)|(?:могу|можем)\s+(?:предложить|дать|заплатить)|"
                   r"предлагаю|могу\s+купить|давайте\s+за)\s*$", re.I)


BUDGET = re.compile(r"\b(?:располага\w*|рассчитыва\w*\s+на|бюджет\w*|у меня есть|на руках|потолок|максимум)\s*[:=]?\s*$", re.I)


ACCEPT = re.compile(r"^\s*[,.-]?\s*(?:заберу|возьму|куплю|готов\w* взять)\b", re.I)


def expand(row, old, mode):
    m = PRICE.fullmatch(old)
    if not m or m["scale"] or m["currency"] or not re.sub(r"\s+", "", m["number"]).isdecimal():
        return old
    anchor = numeric_value(m)
    chat = json.loads(row["payload"])
    proposals = []
    short_turns = []
    for j, msg in enumerate(chat):
        if msg["side"]:
            continue
        text = msg["text"]
        for option in PRICE.finditer(text):
            scale = option["scale"]
            value = PRICE.fullmatch(option["number"])
            if not value or numeric_value(value) != anchor:
                continue
            if not scale and not option["currency"]:
                short_turns.append(j)
                continue
            if not scale or number_role(text, *option.span()):
                continue
            before = text[max(0, option.start() - 70):option.start()]
            after = text[option.end():option.end() + 40]
            support = bool(OFFER.search(before))
            if mode != "direct":
                support = support or bool(BUDGET.search(before)) or bool(ACCEPT.match(after))
            if support:
                proposals.append((j, numeric_value(option), option.group()))
    available = [(j, value, raw) for j, value, raw in proposals if any(j < short for short in short_turns)]
    if mode == "broad":
        available = proposals
    if len({value for _, value, _ in available}) != 1:
        return old
    return max(available, key=lambda x: (len(x[2]), -x[0]))[2]
