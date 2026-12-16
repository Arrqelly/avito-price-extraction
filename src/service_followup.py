"""Поиск пропущенных предложений по ходу разговора в услугах."""


import json
import re
from service_actions import EXTRA_PAYMENT, QUOTE, judge
from service_commitment import amounts
from service_context_veto import ASK_TO_SELL, reason
from service_reranker import matches, money
from baseline import PRICE, numeric_value
from budget_ranker import MARKERS
from number_context import TECHNICAL, UNIT
from ranknet_nonprice_experiment import number_role


VALUE = re.compile(r"\b(?:бюджет\w*|стоимост\w*|цена|сумма|оплат\w*|заказ\w*)\b", re.I)


ASK_AMOUNT = re.compile(r"\b(?:какой бюджет|ваш бюджет|на какой бюджет|"
                        r"сколько\s+(?:вы\s+|сами\s+)?(?:готов\w*|можете)\s+(?:заплатить|платить|дать)|"
                        r"на какую сумму (?:вы )?рассчитыва\w*)\b", re.I)


SELLER_INTENT = re.compile(r"\b(?:отдам|выкуп\w*|цена за которую продадите|прода[юм]|"
                          r"хочу продать|за сколько продадите|рассматрива\w* продажу)\b", re.I)


ORDER = re.compile(r"\b(?:заказал[аи]?|уже договорил(?:ся|ась|ись)|"
                   r"уже наш[её]л[аи]?|уже оформил[аи]?|взял[аи]?)\b", re.I)


PAST = re.compile(r"\b(?:раньше|когда-то|в прошлом|в том году|год назад|месяц назад|был[аио])\b", re.I)


PRESENT_ORDER = re.compile(r"\b(?:для (?:этой|текущей|нашей) задачи|нам достаточно|"
                           r"этот вариант подходит|на текущий заказ|на этот раз|уже оформил[аи]?)\b", re.I)


BUYER_ACCEPT = re.compile(r"\b(?:запишите|бронирую|забронируйте|заберу|закажу|"
                          r"заказываю|заплачу|готов\w*\s+(?:заплатить|заказать|брать)|"
                          r"давайте|меня устраивает|нас устраивает|мне подходит)\b", re.I)


AFTER_PRICE = re.compile(r"^\W*(?:(?:рублей|руб|р|тысяч|тыс)\b\W*)?"
                         r"(?:даю|заплачу|заплатим|дам|да[её]м|могу заплатить)\b", re.I)


BUDGET_PREFIX = re.compile(r"^\W*(?:для начала|на первое время|ориентировочно|пока|примерно|около|"
                           r"рассчитываем на|рассчитывал\w* на|думаю|до|в пределах)?\W*$", re.I)


BUDGET_ALLOCATION = re.compile(r"^\W*(?:для начала\s+|пока\s+|примерно\s+)?"
                               r"\d+(?:\s*тыс\w*|\s*к)?\s+по\s+[а-яa-zё]+\s+"
                               r"\d+(?:\s*тыс\w*|\s*к)?\s+по\s+[а-яa-zё]+", re.I)


COUNTER = re.compile(r"(?:^|[.?!;])\s*(?:(?:а|тогда|может|а можно|давайте|ну)\s+)*за\s*$", re.I)


ASK_FORM = re.compile(r"^\W*(?:(?:не\s+(?:получится|выйдет|сможете|можете|как)|можно|сможете|"
                      r"сделаете|устроит|подойд[её]т|договоримся)[^.?!]*)?\s*\?", re.I)


SELLER_ACCEPT = re.compile(r"\b(?:договорились|сделаем|смогу|подойд[её]т|можно|соглас\w*|"
                           r"устраивает|берусь|записал\w*|готов\w*|да)\b", re.I)


WEAK_ACCEPT = re.compile(r"^\s*(?:да\b|давайте\b|хорошо\b|договорились\b|"
                         r"конечно\b|можно\b|записал\w*\b)", re.I)


DECLINE = re.compile(r"\b(?:дорог\w*|не\s+(?:соглас\w*|подходит|устраивает|получится|"
                     r"смогу|сделаем|готов\w*)|нельзя|откажусь)\b", re.I)


SAME_CLAUSE_NEGATION = re.compile(r"\b(?:не|без)\s+(?:за\s+)?$", re.I)


PLACEHOLDER = re.compile(r"<[^>]*>")


ORDINAL = ("direct_payment", "completed_order", "budget_reply", "explicit_acceptance", "seller_accepted", "counter_offer")


def has_price(text):
    return bool(VALUE.search(text) or any(m["scale"] or m["currency"] for m in PRICE.finditer(text)))


def context(chat, j, m):
    buyer = chat[j]["text"]
    a, b = m.span()
    before = buyer[max(0, a-120):a]
    after = buyer[b:b+110]
    local = before + " " + after
    before_turn = next((msg["text"] for msg in reversed(chat[max(0, j-5):j]) if msg["side"]), "")
    response = next((msg["text"] for msg in chat[j+1:j+4] if msg["side"]), "")
    asked = bool(ASK_AMOUNT.search(before_turn) or MARKERS["ask_budget"].search(before_turn))
    if (ASK_TO_SELL.search(before_turn) or SELLER_INTENT.search(before_turn) or SELLER_INTENT.search(before)
            or EXTRA_PAYMENT.search(local) or SAME_CLAUSE_NEGATION.search(before)
            or UNIT.match(after) or number_role(buyer, a, b)
            or any(t.start() <= a < t.end() for t in TECHNICAL.finditer(buyer))
            or any(t.start() <= a < t.end() for t in PLACEHOLDER.finditer(buyer))):
        return ""
    quoted = bool(QUOTE.search(before + " " + after[:28]))
    if ORDER.search(before) and not PAST.search(before) and (asked or PRESENT_ORDER.search(local)):
        if not DECLINE.search(after):
            return "completed_order"
    if quoted:
        return ""
    if DECLINE.search(after) and not ("?" in after[:32] and ASK_FORM.match(after)):
        return ""
    if AFTER_PRICE.search(after):
        return "direct_payment"
    if asked and (BUDGET_PREFIX.fullmatch(before) and not after.strip(" ,.:;!?—-")
                  or BUDGET_ALLOCATION.match(buyer)):
        return "budget_reply"
    if BUYER_ACCEPT.search(local) and (m["scale"] or m["currency"] or has_price(before_turn)):
        return "explicit_acceptance"
    if not COUNTER.search(before) or not ASK_FORM.match(after):
        return ""
    arguments = amount_for_echo(money(m[0]))
    mentioned_before = any(any(amounts(msg["text"], *arguments))
                           for msg in chat[max(0, j-5):j] if msg["side"])
    if mentioned_before:
        return ""
    explicit_reply = any(SELLER_ACCEPT.search(response[max(0, lo-20):hi+40])
                         and not DECLINE.search(response[max(0, lo-20):hi+40])
                         for lo, hi in amounts(response, *arguments))
    if explicit_reply or WEAK_ACCEPT.search(response) and not DECLINE.search(response[:130]) and has_price(before_turn):
        return "seller_accepted"
    if has_price(before_turn) or asked or m["currency"] or m["scale"]:
        return "counter_offer"
    return ""


def amount_for_echo(amount):
    value, dollar, bare = amount
    return value, bare, dollar


def collect(data, base, records, rank, cat, cuts, prior):
    examples = []
    for i, (row, old, opts, a, b, cut) in enumerate(zip(data, prior, records, base["offsets"][:-1],
                                                       base["offsets"][1:], cuts, strict=True)):
        if row["vertical"] != "Services" or old != "NONE":
            continue
        chat = json.loads(row["payload"])
        if not chat:
            continue
        values = {}
        top = float(rank[a:b].max(initial=-20.))
        for k, (raw, _) in enumerate(opts, a):
            val = (float(rank[k]), float(cut-cat[k]))
            if raw not in values or val[0] > values[raw][0]:
                values[raw] = val
        refs = matches(chat)
        offers = []
        seen = set()
        for j, buyer in enumerate(chat):
            if buyer["side"]:
                continue
            for m in PRICE.finditer(buyer["text"]):
                raw = m[0]
                cue = context(chat, j, m)
                if not cue or (raw, cue) in seen:
                    continue
                seen.add((raw, cue))
                _, excluded = judge(row, raw, chat, refs)
                if excluded or reason(row, raw):
                    continue
                r_score, distance = values.get(raw, (-20., float("inf")))
                offers.append(dict(raw=raw, reason=cue, distance=distance, rank_gap=top-r_score,
                                   in_pool=raw in values, value=numeric_value(m), turn=j))
        if offers:
            examples.append((i, offers))
    return examples


def pick(offers, limits, open_search):
    eligible = [r for r in offers if
                (r["distance"] <= limits.get(r["reason"], -100.) and r["rank_gap"] <= 3.2)
                or (open_search and (r["reason"] == "direct_payment" or
                    not r["in_pool"] and r["reason"] in ("completed_order", "budget_reply", "seller_accepted")))]
    if not eligible:
        return None
    return min(eligible, key=lambda x: (ORDINAL.index(x["reason"]), -x["value"], x["rank_gap"], -x["turn"]))


def select(prior, examples, limits, open_search):
    result, changes = prior.copy(), {}
    for i, options in examples:
        found = pick(options, limits, open_search)
        if found is not None:
            result[i] = found["raw"]
            changes[i] = found
    return result, changes
