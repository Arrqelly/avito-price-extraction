"""Поддержанные текстом замены в услугах."""


import json
import re
import numpy as np
from service_context_veto import reason
from service_reranker import corresponds, matches, money
from service_review import VETO
from technical import get_role
from baseline import PRICE


BUDGET = re.compile(r"\b(?:бюджет\w*|максимум|ценовой потолок|потолок по бюджету|не больше|на руках|"
                    r"рассчитыва\w*|думал\w*|ожида\w*|предлагаю|могу (?:дать|предложить|заплатить))"
                    r"\b[^.?!;\n\d]{0,20}$", re.I)


ACTION = re.compile(r"\b(?:можете|можно|сможете|есть возможность|согласны|возьметесь|возьмётесь|"
                    r"сделаете|сделать|приехать|договориться|договоримся|"
                    r"возьму|закажу|заберу|куплю|заплачу|готов\w*(?:\s+взять)?)\b", re.I)


DECLINE = re.compile(r"\b(?:дорого|не устраивает|не подходит|не согласен|не готов\w*)\b", re.I)


WORK_RATE = re.compile(r"\b(?:слайд\w*|карточк\w*|час\w*|квадрат\w*|метр\w*|штук\w*|единиц\w*)\b", re.I)


INTERESTED = re.compile(r"\b(?:интересно|возьм[её]тесь|согласны|подойд[её]т|устраива\w*)\b", re.I)


IF_YES = re.compile(r"\b(?:если да|если верно|если всё верно|если все верно)\b", re.I)


QUOTE = re.compile(r"\b(?:наш[её]л[аи]?|у других|в другом месте|покупал\w*|заказывал\w*|"
                   r"предлага(?:ют|л[аи]?)|сказал[аи]?|насчитал[аи]?|озвучил[аи]?|"
                   r"обошл[аои]сь|расценки|берите|в объявлении)\b", re.I)


SALE = re.compile(r"\b(?:отдам|прода[юм]|продать|выкуп\w*|реализова\w*|по чем забер[её]те)\b", re.I)


QUESTION = re.compile(r"\b(?:это|правильно|верно|входит|включено|имели в виду)\b", re.I)


EXTRA_PAYMENT = re.compile(r"\b(?:доплат\w*|предоплат\w*|при обмене|за обмен)\b", re.I)


PAST_BUDGET = re.compile(r"\b(?:был[аио]?\s+запуск|(?:по)?пробова\w*|запускал\w*|потрат\w*|истрати\w*)\b", re.I)


CURRENT_BUDGET = re.compile(r"\b(?:сейчас|теперь|новый бюджет|на этот раз)\b", re.I)


NEGOTIATION = re.compile(r"\b(?:у вас|вы)\b[^.!?\n]{0,32}(?:уступ\w*|скидк\w*|торг\w*|сниз\w*)", re.I)


ANCHORS = ("budget", "request", "rate_offer", "conditional_order")


def local_action(text, a, b):
    head = text[max(0, a-115):a]
    head = re.split(r"[!?;\n]", head)[-1]
    tail = text[b:b+85]
    span = head + " " + tail
    if QUOTE.search(span) or SALE.search(head) or EXTRA_PAYMENT.search(head[-50:] + " " + tail[:30]):
        return ""
    if BUDGET.search(head):
        if PAST_BUDGET.search(text[max(0, a-180):a]) and not CURRENT_BUDGET.search(head):
            return ""
        return "budget"
    if DECLINE.search(tail):
        return ""
    if re.search(r"\bза\s*$", head, re.I) and ACTION.search(span):
        return "request"
    m = PRICE.fullmatch(text[a:b].strip())
    if m and (m["scale"] or m["currency"]) and WORK_RATE.search(span) and INTERESTED.search(tail):
        return "rate_offer"
    if IF_YES.search(tail) and re.search(r"\b(?:можно|запишите|записаться)\b", tail, re.I):
        return "conditional_order"
    return ""


def judge(row, raw, chat=None, references=None):
    if not raw or raw == "NONE":
        return "", ""
    if chat is None:
        chat = json.loads(row["payload"])
    if references is None:
        references = matches(chat)
    if not PRICE.fullmatch(raw.strip(" .")):
        return "", ""
    matched = re.compile(r"(?<![\w.,])" + re.escape(raw) + r"(?!\w|[.,]\d)")
    actions, foreign = [], []
    negotiation = False
    current_value = money(raw)
    for j, msg in enumerate(chat):
        if msg["side"]:
            continue
        text = msg["text"]
        for m in matched.finditer(text):
            a, b = m.span()
            cue = local_action(text, a, b)
            if cue:
                actions.append(cue)
                foreign.append(False)
                continue
            quoted_here = bool(QUOTE.search(text[max(0, a-60):b+26]))
            negotiation |= bool(NEGOTIATION.search(text[b:b+80]))
            past_quotes = False
            for k in range(max(0, j-5), j):
                turn = chat[k]
                same = [span for span in references[k] if corresponds(current_value, span[2])]
                if turn["side"]:
                    if "?" in text[b:b+65] and QUESTION.search(text[max(0, a-30):b+60]) and same:
                        past_quotes = True
                    continue
                if any(QUOTE.search(turn["text"][max(0, x-55):y+38]) for x, y, _ in same):
                    past_quotes = True
            foreign.append(quoted_here or past_quotes)
    if actions:
        return next(name for name in ANCHORS if name in actions), ""
    verdict = reason(row, raw)
    if verdict in VETO:
        return "", verdict
    return "", "other_price" if foreign and all(foreign) and not negotiation else ""


def prepare(data, base, rec, rank, cat, cuts, prior):
    out = []
    for i, (row, candidates, a, b, cutoff, old) in enumerate(zip(
            data, rec, base["offsets"][:-1], base["offsets"][1:], cuts, prior, strict=True)):
        if row["vertical"] != "Services" or a == b:
            continue
        chat = json.loads(row["payload"])
        refs = matches(chat)
        old_flag, veto = judge(row, old, chat, refs)
        local = rank[a:b]
        top = float(np.max(local))
        ordered = dict.fromkeys([*np.argsort(local)[::-1][:7], *np.argsort(cat[a:b])[::-1][:5]])
        considered = {}
        for k in ordered:
            raw, vector = candidates[k]
            if raw in considered or local[k] < top - 4.:
                continue
            if get_role(chat, raw, vector):
                continue
            evidence, _ = judge(row, raw, chat, refs)
            if evidence:
                considered[raw] = (evidence, float(local[k]), float(cutoff - cat[a+k]))
        choices = sorted(((raw, *value) for raw, value in considered.items()), key=lambda c: -c[2])
        out.append((i, veto if not old_flag else "", choices))
    return out


def apply(prior, cases, veto_flags, cutoffs):
    result = prior.copy()
    for i, veto, choices in cases:
        old = prior[i]
        if veto in veto_flags:
            result[i] = "NONE"
        if old != "NONE":
            continue
        for raw, evidence, _, distance in choices:
            if distance <= cutoffs.get(evidence, float("-inf")):
                result[i] = raw
                break
    return result
