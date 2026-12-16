"""Проверка направления сделки и роли числа по соседним репликам."""


import json
import re
from baseline import PRICE


BUYER_SALE = re.compile(r"\b(?:отдам|прода[юм]|готов\w*\s+продать|могу отдать)\s+за\s*$", re.I)


ASK_TO_SELL = re.compile(r"\b(?:готов\w*|сможете|согласны|хотите)\s+(?:вы\s+)?продать\b|\bрассматрива\w*\s+продажу\b", re.I)


PURCHASE = re.compile(r"\b(?:куплю|заберу|закажу|заплачу|приобрету|бюджет\w*|готов\w*\s+купить)\b", re.I)


RESALE = re.compile(r"\b(?:перепрода\w*|реализова\w*|выставить на продажу)\b[^.!?\n]{0,40}$", re.I)


DATE = re.compile(r"(?:0?[1-9]|[12]\d|3[01])[./](?:0?[1-9]|1[012])")


TIME = re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b")


SCHEDULE = re.compile(r"\b(?:окошк\w*|запис\w*|встреч\w*|расписани\w*|"
                      r"после работы|утром|вечером|по времени|свободн\w*|поздно|время)\b", re.I)


DIMENSION = re.compile(r"\b(?:мм|см|ширин\w*|толщин\w*|высот\w*|сечени\w*|габарит\w*|размер\w*)\b", re.I)


ALTERNATIVES = re.compile(r"^\s*\d+(?:\s*[/,]|\s+или|\s+либо)\s*\d+[.!?\s]*$")


UNAFFORDABLE = re.compile(r"^\W*(?:(?:за|в|сутки|час|нам|мне|для|нас|меня|это|слишком|"
                          r"очень|будет|стоит|конечно|всё|все|равно)\b\W*){0,6}"
                          r"(?:дорого\w*|не по карману|много\b|перебор\b)", re.I)


def mention(turns, j, a, b, raw):
    text = turns[j]["text"]
    before, after = text[max(0, a-90):a], text[b:b+90]
    msg_before = turns[max(0, j-3):j]
    previous_seller = next((m["text"] for m in reversed(msg_before) if m["side"]), "")
    local = "\n".join(m["text"] for m in turns[max(0, j-4):j+2])
    parsed = PRICE.fullmatch(raw.strip())
    if BUYER_SALE.search(before) or ASK_TO_SELL.search(previous_seller) and not PURCHASE.search(before + " " + after):
        return "sale_by_buyer"
    if RESALE.search(before):
        return "resale_estimate"
    if UNAFFORDABLE.search(after):
        return "explicit_rejection"
    if parsed and not (parsed["scale"] or parsed["currency"]):
        if DATE.fullmatch(raw) and TIME.search(local) and SCHEDULE.search(local):
            return "appointment_date"
        if (raw.isdecimal() and not before.strip() and not after.strip(".,?! ")
                and ALTERNATIVES.fullmatch(previous_seller) and DIMENSION.search(local)
                and re.search(r"(?<!\d)" + re.escape(raw) + r"(?!\d)", previous_seller)):
            return "dimension_choice"
    return ""


def reason(row, raw):
    if raw == "NONE" or not any(c.isdigit() for c in raw):
        return ""
    turns = json.loads(row["payload"])
    matches = re.compile(r"(?<![\w.,])" + re.escape(raw) + r"(?!\w|[.,]\d)")
    roles = {mention(turns, j, *m.span(), raw) for j, turn in enumerate(turns) if not turn["side"]
             for m in matches.finditer(turn["text"])}
    return next(iter(roles)) if len(roles) == 1 else ""
