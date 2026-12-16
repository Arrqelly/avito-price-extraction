"""Поправка к RankNet для размера скидки и подтверждённой цены."""


import json
import re
from pathlib import Path
import numpy as np
import bigru_pairwise as pair
from baseline import PRICE
from ranknet_nonprice_experiment import KINDS, selected_roles
from runtime import WEIGHTS


MODEL = WEIGHTS / "ranknet_discount_policy.json"


FEATURES = ("explicit_discount", "ambiguous_discount", "confirmed_price")


DISCOUNT = re.compile(
    r"\b(?P<word>скидк\w*|уступ\w*|скин\w*|сброс\w*|сниз\w*)\s*"
    r"(?:(?:еще|ещё|нам|мне|пожалуйста|цену|хотя\s+бы|по\s+цене)\s+)*"
    r"(?:(?P<prep>на|в|за|до)\s*)?$", re.I,
)


PERCENT = re.compile(r"^\s*%")


FINAL_PRICE = re.compile(r"\b(?:край\w*|итогов\w*|потолок|цен[ауы]|стоимост\w*|сумм[ауы]|максимум)\b", re.I)


CONFIRMS = re.compile(r"\s*(?:да|верно|точно|правильно|все верно|всё верно)[.!,\s]*", re.I)


def mentioned_roles(chat, turn):
    text = chat[turn]["text"]
    reply = chat[turn + 1] if turn + 1 < len(chat) else None
    confirms = bool(reply and reply["side"] and CONFIRMS.fullmatch(reply["text"]))
    mentions = []
    for m in PRICE.finditer(text):
        left, right = text[max(0, m.start() - 60):m.start()], text[m.end():m.end() + 40]
        discount = DISCOUNT.search(left)
        prep = discount["prep"] if discount else None
        has_discount_noun = bool(discount and discount["word"].lower().startswith("скидк"))
        if discount and prep not in {"за", "до"}:
            role = 0 if has_discount_noun or prep in {"на", "в"} or PERCENT.match(right) else 1
        elif confirms and FINAL_PRICE.search(left + " " + right) and not PERCENT.match(right):
            role = 2
        else:
            continue
        mentions.append((*m.span(), role))
    return mentions


def discount_features(rows, records, offsets):
    values = np.zeros((offsets[-1], len(FEATURES)), dtype=np.float32)
    for i, (row, items) in enumerate(zip(rows, records, strict=True)):
        if not items:
            continue
        chat = json.loads(row["payload"])
        roles = {}
        for k, (raw, x) in enumerate(items, offsets[i]):
            j, a = int(x[16]), int(x[14])
            if j not in roles:
                roles[j] = mentioned_roles(chat, j)
            if not roles[j]:
                continue
            digits = [a + p for p, c in enumerate(raw) if c.isdecimal()]
            if not digits:
                continue
            for start, end, role in roles[j]:
                if start <= digits[0] <= digits[-1] < end:
                    if role == 2 and (a, a + len(raw)) != (start, end):
                        continue
                    values[k, role] = 1 if role == 2 else -1
        local = values[offsets[i]:offsets[i + 1]]
        if not local[:, :2].any():
            local[:, 2] = 0
    return values


def answers(rows, records, data, scores, cat, enabled):
    top = pair.top_prices(scores, data)
    roles = selected_roles(rows, records, scores, data[2])
    return ["NONE" if KINDS.get(role) in enabled else raw
            for raw, role in zip(pair.rerank(cat, top), roles, strict=True)]
