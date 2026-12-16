"""Проверка технических чисел и количеств в четырёх вертикалях."""


import json
import re
from baseline import PRICE
from number_context import UNIT
from ranknet_nonprice_experiment import KINDS, number_role


SPEC = re.compile(r"\b(?:пробег\w*|артикул\w*|модель\s+номер|дата|год выпуска|метраж|площадь|"
                  r"отопитель\s+код|код ошибки|код запчасти)\s*[:=№#]?\s*$", re.I)


DATE = re.compile(r"\b(?:до|после|к|с|на|от)\s+(?P<date>\d{1,2}[./]\d{1,2})(?![.\d])", re.I)


def get_role(chat, raw, x):
    j, start = int(x[16]), int(x[14])
    text = chat[j]["text"]
    end = start + len(raw)
    role = number_role(text, start, end)
    if role:
        return KINDS[role]
    if any(m.span("date") == (start, end) for m in DATE.finditer(text)):
        return "short_date"
    money = PRICE.fullmatch(raw.strip(" ."))
    if money and not (money["scale"] or money["currency"]):
        if SPEC.search(text[max(0, start - 45):start]):
            return "specification"
        if UNIT.match(text[end:]):
            return "quantity"
    return ""


def best_roles(data, records, scores, offsets):
    output = []
    for i, (row, items) in enumerate(zip(data, records, strict=True)):
        if not items:
            output.append(("NONE", ""))
            continue
        a, b = offsets[i:i + 2]
        raw, x = items[int(scores[a:b].argmax())]
        output.append((raw, get_role(json.loads(row["payload"]), raw, x)))
    return output
