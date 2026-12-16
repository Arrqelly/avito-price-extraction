"""Проверка направления сделки и роли числа после восстановления предложений."""


import json
import re
from service_actions import judge
from service_reranker import matches
from service_context_veto import ASK_TO_SELL
from baseline import PRICE
from ranknet_nonprice_experiment import number_role


SOLICIT = re.compile(r"\b(?:вам не нуж\w*|вам интерес\w*|вас не интересует|"
                     r"интересует вас покупка|рассмотрите выкуп|хочу продать|нужно продать)\b", re.I)


SELL = re.compile(r"\b(?:выкуп\w*|прода[юм]|отдам|готов\w* продать|забер[её]те|продаж\w*)\b", re.I)


OBJECT = re.compile(r"\b(?:пробег\w*|оформлен\w*|коробк\w*|состояни\w*|"
                    r"комплект\w*|новый|новое|товар\w*|свой|своя|в наличии)\b", re.I)


SELLER_PROMPT = re.compile(r"\b(?:крайняя цена|ниже какой|самая крайняя|"
                            r"минимальн\w*\s+(?:цен\w*|сумм\w*)|готов\w*\s+(?:вы\s+)?продать)\b", re.I)


ASK_OWN_SALE = re.compile(r"\b(?:готов\w*|согласны|хотите)\s+(?:вы\s+)?продать\b", re.I)


DELIVER_ITEM = re.compile(r"\b(?:продам|отдам|уступлю)\s+за\s*$", re.I)


ITEM_SALE = re.compile(r"\b(?:одним лотом|если\s+(?:вы\s+)?забер[её]те|"
                       r"по состоянию|по кузову|пробег\w*|комплект\w*|с коробкой)\b", re.I)


BUYS = re.compile(r"\b(?:куплю|хочу купить|готов\w* (?:купить|заплатить)|"
                  r"мой бюджет|закажу|нужно сделать|за сколько сделаете)\b", re.I)


UNITS = re.compile(r"(?<!\w)(?:гр|кг|грамм\w*|килограмм\w*|мм|см|метр\w*|гб|гигабайт\w*)\b|\d\s*(?:гр|кг|мм|см|гб)\b", re.I)


CHARGE_AFTER = re.compile(r"^\W*(?:доставк\w*|предоплат\w*|доплат\w*|скидк\w*)\b", re.I)


CHARGE_BEFORE = re.compile(r"\b(?:доставк\w*|предоплат\w*|доплат\w*|скидк\w*)\s*[:=—-]?\s*$", re.I)


PRICE_DISBELIEF = re.compile(r"\b(?:впервые слышу|никогда не слышал[аи]?|"
                             r"вы назвали|увидел[аи]? цену|вижу цену|прочитал[аи]? цену)\s*[:—-]?\s*$", re.I)


BASE = {"completed_sale", "physical_quantity", "ancillary_amount", "reference_price"}


def role_for_occurrence(chat, j, a, b, raw):
    text = chat[j]["text"]
    before, after = text[:a], text[b:]
    last = next((m["text"] for m in reversed(chat[max(0, j-5):j]) if m["side"]), "")
    local = before[-75:] + " " + after[:85]
    original = " ".join(m["text"] for m in chat[:j+1] if not m["side"])
    m = PRICE.fullmatch(raw.strip())
    if number_role(text, a, b) == "completed_sale":
        return "completed_sale"
    if m and not (m["scale"] or m["currency"]) and raw.isdecimal() and (
        not before.strip(" ,.:;!?—-") and not after.strip(" ,.:;!?—-") and UNITS.search(last) and
        re.search(r"(?<!\d)" + re.escape(raw) + r"(?!\d)", last)
    ):
        return "physical_quantity"
    if (CHARGE_AFTER.search(after) or CHARGE_BEFORE.search(before)) and not BUYS.search(local):
        return "ancillary_amount"
    if PRICE_DISBELIEF.search(before[-65:]) and not BUYS.search(local):
        return "reference_price"
    direct_sale = (SOLICIT.search(original) and OBJECT.search(original) and
                   not BUYS.search(local) or SELLER_PROMPT.search(last) and SELL.search(original)
                   or ASK_TO_SELL.search(last) and OBJECT.search(original))
    if not BUYS.search(local) and (ASK_OWN_SALE.search(last) or
                                  DELIVER_ITEM.search(before) and ITEM_SALE.search(original)):
        return "explicit_reverse_sale"
    if direct_sale and not BUYS.search(local):
        return "reverse_sale"
    return ""


def classify(row, raw):
    if raw == "NONE" or not any(ch.isdigit() for ch in raw):
        return ""
    chat = json.loads(row["payload"])
    refs = matches(chat)
    if judge(row, raw, chat, refs)[0]:
        return ""
    pattern = re.compile(r"(?<![\w.,])" + re.escape(raw) + r"(?!\w|[.,]\d)")
    decisions = {role_for_occurrence(chat, j, *m.span(), raw) for j, msg in enumerate(chat) if not msg["side"]
                 for m in pattern.finditer(msg["text"])}
    return next(iter(decisions)) if len(decisions) == 1 else ""


def apply(data, old, permitted):
    after, reasons = old.copy(), {}
    for i, (row, raw) in enumerate(zip(data, old, strict=True)):
        if row["vertical"] == "Services" and (role := classify(row, raw)) in permitted:
            after[i] = "NONE"
            reasons[i] = role
    return after, reasons
