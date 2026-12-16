"""Поддержка разговорных обозначений суммы в явных предложениях покупателя."""


import json
import re
from service_actions import BUDGET, EXTRA_PAYMENT, QUOTE, SALE
from service_context_veto import ASK_TO_SELL
from service_followup import ASK_AMOUNT


SLANG = re.compile(r"(?<![\w.,])(?P<number>\d+(?:[.,]\d{1,2})?)\s*"
                   r"(?:[кk]а(?:шек)?|косар(?:ь|я|ей)|тыр(?:а|ов)?|тыщ[её]н(?:ка|ок))(?!\w)", re.I)


SEPARATED = re.compile(r"(?<![\w.,])(?P<number>\d{1,3}(?:['’]\d{3})+)(?!\w)", re.I)


PURCHASE = re.compile(r"\b(?:договор\w*|сможем|можете|сможете|приедете|поедете|"
                      r"сделаете|сделать|возьм[её]тесь|заплачу|куплю|возьму|"
                      r"закажу|давайте|готов\w* заплатить|можно)\b", re.I)


REFUSAL = re.compile(r"\b(?:дорог\w*|не\s+(?:договор\w*|продам|куплю|смогу|"
                     r"потяну|готов\w*|выходит|выйдет)|много|не по карману)\b", re.I)


MASK = re.compile(r"<[^>]*>")


def offers(row):
    chat = json.loads(row["payload"])
    result = []
    for j, msg in enumerate(chat):
        if msg["side"]:
            continue
        text = msg["text"]
        previous = next((p["text"] for p in reversed(chat[max(0, j-5):j]) if p["side"]), "")
        if ASK_TO_SELL.search(previous):
            continue
        for pattern, multiplier, flag in ((SLANG, 1000, "colloquial_scale"), (SEPARATED, 1, "digit_groups")):
            for m in pattern.finditer(text):
                a, b = m.span()
                before, after = text[max(0, a-80):a], text[b:b+80]
                local = before + " " + after
                if (any(p.start() <= a < p.end() for p in MASK.finditer(text)) or EXTRA_PAYMENT.search(local)
                        or QUOTE.search(local) or SALE.search(before) or REFUSAL.search(after)):
                    continue
                direct = re.search(r"\bза\s*$", before, re.I) and PURCHASE.search(local)
                positive = BUDGET.search(before) or (
                    ASK_AMOUNT.search(previous) and not before.strip(" ,.:;!?—-") and not after.strip(" ,.:;!?—-")
                )
                if not (direct or positive):
                    continue
                digits = m["number"].replace("'", "").replace("’", "").replace(",", ".")
                result.append((float(digits) * multiplier, m[0], flag))
    return sorted(result, reverse=True)


def recover(data, prior, selected):
    output, changes = prior.copy(), []
    for i, (row, old) in enumerate(zip(data, prior, strict=True)):
        if row["vertical"] != "Services" or old != "NONE":
            continue
        acceptable = [item for item in offers(row) if item[2] in selected]
        if acceptable:
            _, raw, reason = acceptable[0]
            output[i] = raw
            changes.append(dict(chat_id=row["chat_id"], previous=old, updated=raw, reason=reason))
    return output, changes
