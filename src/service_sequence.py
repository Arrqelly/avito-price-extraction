"""Восстанавливает цену по цепочке «сумма, подтверждение, заказ»."""


import json
import re
from service_actions import EXTRA_PAYMENT, QUOTE
from service_commitment import amounts
from service_context_veto import ASK_TO_SELL, reason
from service_direction import classify as direction
from service_followup import amount_for_echo, has_price
from service_reranker import money
from baseline import PRICE, numeric_value
from number_context import TECHNICAL, UNIT
from ranknet_nonprice_experiment import number_role


ORDERED_ELSEWHERE = re.compile(
    r"\b(?:уже\s+)?(?:заказал[аи]?|договорил(?:ся|ась|ись)|забронировал[аи]?|оформил[аи]?|"
    r"наш[её]л[аи]?\s+(?:более\s+)?выгодн\w*\s+(?:вариант|предложени\w*)|"
    r"уже\s+наш[её]л[аи]?\s+(?:мастера|исполнителя|перевозчика))\b", re.I
)


ABOUT_PRICE = re.compile(r"\b(?:если\s+не\s+секрет|за сколько|сколько вышло|в какую сумму|"
                         r"по какой цене|какая (?:у них )?цена|какой бюджет)\b", re.I)


ASK_BOOK = re.compile(r"\b(?:записать|забронировать|бронируем|подтверждаете заказ|на какое время|"
                     r"на какой день|когда вас ждать|назначим|оплатить)\b", re.I)


COMMIT = re.compile(r"\b(?:запишите|забронируйте|бронирую|забронировал[аи]?|"
                    r"оформляйте|заказываю|закажу|готов\w* (?:оплатить|заказать|заплатить)|"
                    r"давайте (?:запишемся|забронируем|оформим|закажем)|"
                    r"устраивает|подходит|соглас[её]н|согласна|договорились)\b", re.I)


CONFIRM = re.compile(r"^\W*(?:да\b|давайте\b|подходит\b|хорошо\b|ок(?:ей)?\b|"
                     r"верно\b|конечно\b|договорились\b|всё верно\b)", re.I)


PRICE_CHECK = re.compile(r"\b(?:это|правильно|верно|получается|итого|входит|включено|за вс[её])\b", re.I)


REJECT = re.compile(r"\b(?:дорог\w*|не\s+(?:подходит|устраивает|потяну|готов\w*|могу|могли бы|"
                    r"смогу|выйдет|получится)|откажусь|не будем|буду думать|подумаю)\b", re.I)


PAST = re.compile(r"\b(?:раньше|когда-то|в прошлом|в том году|год назад|месяц назад|"
                  r"покупал\w*|заказывал\w*)\b", re.I)


SELLING = re.compile(r"\b(?:выкуп\w*|прода[юм]|отдам|готов\w* продать|не продам|купите у меня)\b", re.I)


DECISION = re.compile(r"\b(?:если подходит|нормально|подойдет|подойдёт|"
                      r"сойд[её]т|согласны|по рукам|беру|могу дать)\b", re.I)


OWN_QUESTION = re.compile(r"\b(?:а\s+)?за\s*$|\b(?:как насчет|как насчёт|давайте|"
                          r"может(?:е)? за|можно за|а по)\s*$", re.I)


PLACEHOLDER = re.compile(r"<[^>]*>")


LABELS = {
    "placed_order": "покупатель сообщил стоимость уже выбранного заказа",
    "confirmed_booking": "покупатель подтвердил заказ после согласования названной суммы",
    "agreed_counter": "собеседник подтвердил встречное предложение покупателя",
    "accepted_quote": "покупатель прямо согласился с названной им ценой",
}


def relevant(turns):
    return [t["text"] for t in turns if t["text"].strip() and not PLACEHOLDER.fullmatch(t["text"].strip())]


def has_same(text, raw):
    return any(amounts(text, *amount_for_echo(money(raw))))


def followup(chat, j, m):
    txt = chat[j]["text"]
    a, b = m.span()
    before, after = txt[max(0, a-110):a], txt[b:b+100]
    if (number_role(txt, a, b) or UNIT.match(after) or SELLING.search(before) or EXTRA_PAYMENT.search(before+after)
            or any(t.start() <= a < t.end() for t in TECHNICAL.finditer(txt))
            or any(t.start() <= a < t.end() for t in PLACEHOLDER.finditer(txt))
            or REJECT.search(after)):
        return ""
    nearby = chat[max(0, j-5):j]
    prior_self = relevant(m for m in nearby if not m["side"])
    prior_seller = relevant(m for m in nearby if m["side"])
    previous = prior_seller[-1] if prior_seller else ""
    next_turns = chat[j+1:j+8]
    next_seller = relevant(m for m in next_turns if m["side"])
    next_buyer = relevant(m for m in next_turns if not m["side"])
    reply = next_seller[0] if next_seller else ""
    buyer_next = next_buyer[0] if next_buyer else ""
    if ASK_TO_SELL.search(previous) or SELLING.search(previous):
        return ""
    bare = not before.strip(" ,.:;!?—-") or bool(OWN_QUESTION.search(before))
    short_reply = bare and not after.strip(" ,.:;!?—-")
    if ABOUT_PRICE.search(previous) and short_reply and any(
        ORDERED_ELSEWHERE.search(s) and not PAST.search(s) for s in prior_self[-2:]
    ):
        return "placed_order"
    if QUOTE.search(before + after):
        return ""
    previously_quoted = any(has_same(s, m[0]) for s in prior_seller[-2:])
    seller_ok = bool(reply and not REJECT.search(reply) and
                     (CONFIRM.search(reply) or has_same(reply, m[0])))
    own_commit = bool(COMMIT.search(before[-65:] + " " + after[:55]))
    later_commit = bool(buyer_next and not REJECT.search(buyer_next) and (
        COMMIT.search(buyer_next) or ASK_BOOK.search(reply) and CONFIRM.search(buyer_next)))
    price_context = bool(m["currency"] or m["scale"] or has_price(previous) or has_price(reply))
    if price_context and seller_ok and later_commit and (previously_quoted or PRICE_CHECK.search(txt) or bare):
        return "confirmed_booking"
    if price_context and own_commit and previously_quoted:
        return "accepted_quote"
    if OWN_QUESTION.search(before) and seller_ok and not previously_quoted and (
        price_context and any(has_same(s, m[0]) for s in next_seller[:2]) or later_commit
    ):
        return "agreed_counter"
    # Короткое согласие покупателя относится к цене, только если она названа в этой же реплике.
    if price_context and previously_quoted and DECISION.search(after[:45]) and not REJECT.search(after):
        return "accepted_quote"
    return ""


def collect(data, base, rec, rank, cat, cuts, prior):
    examples = []
    for i, (row, old, opts, a, b, limit) in enumerate(zip(data, prior, rec, base["offsets"][:-1],
                                                         base["offsets"][1:], cuts, strict=True)):
        if row["vertical"] != "Services" or old != "NONE":
            continue
        chat = json.loads(row["payload"])
        values = {}
        for k, (raw, _) in enumerate(opts, a):
            candidate = (float(rank[k]), float(limit-cat[k]))
            if raw not in values or candidate[0] > values[raw][0]:
                values[raw] = candidate
        proposals = {}
        for j, msg in enumerate(chat):
            if msg["side"]:
                continue
            for m in PRICE.finditer(msg["text"]):
                raw = m[0]
                cue = followup(chat, j, m)
                if not cue or reason(row, raw) or direction(row, raw):
                    continue
                score, margin = values.get(raw, (-20., float("inf")))
                proposals[raw] = dict(raw=raw, reason=cue, rank=score, distance=margin, value=numeric_value(m))
        if proposals:
            examples.append((i, list(proposals.values())))
    return examples


def apply(prior, options, thresholds):
    result, changes = prior.copy(), {}
    for i, proposals in options:
        valid = [item for item in proposals if item["distance"] <= thresholds.get(item["reason"], -100)]
        if not valid:
            continue
        best = min(valid, key=lambda x: (list(LABELS).index(x["reason"]), -x["value"], -x["rank"]))
        result[i] = best["raw"]
        changes[i] = best
    return result, changes
