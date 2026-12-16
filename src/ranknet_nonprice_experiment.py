"""Проверка роли суммы поверх сохранённого RankNet без MoE."""


import json
import re
from pathlib import Path
import torch
from baseline import PRICE
from number_context import TECHNICAL
from ranknet_selection import QUESTION_POLICY
from runtime import WEIGHTS


POLICY = WEIGHTS / "ranknet_nonprice_policy.json"


IDENTIFIER = re.compile(
    r"\b(?:тн\s*в[эе]д|окпд(?:\s*2)?|артикул|код\s+(?:товара|позиции|модели)|"
    r"вин(?:[- ]код)?|vin(?:[- ]код)?|инн|огрн|номер\s+(?:заказа|детали|договора|модели))"
    r"\s*[:№#=.-]*\s*(?P<value>[\w-]*\d[\w-]*)", re.I,
)


LIST_ITEM = re.compile(r"(?<![\w.,])([1-9])[.)]?[^\S\n]+(?=[а-яёa-z])", re.I)


COMPLETED = re.compile(r"\b(?:продан[аоы]?|продал[аи]?|уехал[аои]?|уш[её]л|ушл[аио])\s+за\s+", re.I)


KINDS = {"identifier": "technical", "technical_format": "technical", "list_item": "technical",
         "completed_sale": "completed_sale"}


def number_role(text, start, end):
    digits = [i for i in range(start, end) if text[i].isdecimal()]
    if not digits:
        return ""
    a, b = digits[0], digits[-1] + 1
    if any(m.start("value") <= a < b <= m.end("value") for m in IDENTIFIER.finditer(text)):
        return "identifier"
    if any(m.start() <= a < b <= m.end() for m in TECHNICAL.finditer(text)):
        return "technical_format"
    markers = list(LIST_ITEM.finditer(text))
    if markers and not text[:markers[0].start()].strip() and [m[1] for m in markers[:3]] == ["1", "2", "3"]:
        for expected, marker in enumerate(markers, 1):
            if int(marker[1]) != expected:
                break
            if marker.span(1) == (a, b):
                money = PRICE.match(text, a)
                if money is None or not (money["currency"] or money["scale"]):
                    return "list_item"
    for mention in COMPLETED.finditer(text):
        if re.search(r"\b(?:не|бы)\s*$", text[:mention.start()], re.I):
            continue
        money = PRICE.match(text, mention.end())
        if money and money.start() <= a < b <= money.end():
            return "completed_sale"
    return ""


def selected_roles(rows, records, scores, offsets):
    roles = []
    for i, (row, items) in enumerate(zip(rows, records, strict=True)):
        role = ""
        if row["vertical"] == "Services" and items:
            raw, x = items[int(scores[offsets[i]:offsets[i + 1]].argmax())]
            j, a = int(x[16]), int(x[14])
            text = json.loads(row["payload"])[j]["text"]
            role = number_role(text, a, a + len(raw))
        roles.append(role)
    return roles


def question_penalty():
    return torch.load(QUESTION_POLICY, map_location="cpu", weights_only=True)["penalty"]
