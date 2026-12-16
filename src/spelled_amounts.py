"""Распознавание составных сумм прописью с сохранением исходной фразы."""


import json
import re
from number_views import MessageView
from baseline import OFFER_AFTER, OFFER_BEFORE
from number_context import UNIT


UNITS = ("ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать "
         "четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать").split()


TENS = "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split()
HUNDREDS = "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split()
VALUES = {w: i for i, w in enumerate(UNITS)}
VALUES.update({w: i * 10 for i, w in enumerate(TENS, 2)})
VALUES.update({w: i * 100 for i, w in enumerate(HUNDREDS, 1)})
VALUES.update({"одна": 1, "одну": 1, "две": 2, "полтора": 1.5, "полторы": 1.5,
               "двухсот": 200, "трехсот": 300, "четырехсот": 400, "пятисот": 500,
               "шестисот": 600, "семисот": 700, "восьмисот": 800, "девятисот": 900})


SCALES = {w: 1000 for w in "тысяча тысячи тысячу тысяч тыс тыщ тыща тыщи тыщу".split()}
SCALES.update({w: 1000000 for w in "миллион миллиона миллионов мильон лям ляма лямов млн".split()})


WORD = re.compile(r"[а-яё]+", re.I)


CURRENCY = re.compile(r"^\s*(?:₽|рубл(?:ь|я|ей)|руб\.?)(?!\w)", re.I)


SHORT_OFFER = re.compile(r"(?:давайте|готов\w*\s*(?:на|дать|заплатить)|предлагаю)\s*[:—-]?\s*$", re.I)


BEFORE_BARE_SCALE = re.compile(r"\d\s*$")


def small_value(words):
    if not words:
        return None
    digits = [VALUES[word] for word in words]
    units = [int(x >= 100) * 2 + int(20 <= x < 100) for x in digits]
    if len(digits) > 1 and any(x <= y for x, y in zip(units, units[1:])):
        return None
    return sum(digits)


def amount(words):
    total, last = 0, float("inf")
    group = []
    for word in words:
        if word in VALUES:
            group.append(word)
            continue
        scale = SCALES[word]
        value = small_value(group) if group else 1
        if value is None or scale >= last:
            return None
        total += scale * value
        last = scale
        group.clear()
    value = small_value(group) if group else 0
    if value is None:
        return None
    if last == 1000000 and value >= 10:
        value *= 1000
    total += value
    return int(total) if total and int(total) == total else None


def replacements(text, allow_bare):
    matches = list(WORD.finditer(text))
    k = 0
    while k < len(matches):
        begin = k
        words = []
        latest = None
        for j in range(begin, min(len(matches), begin + 8)):
            m = matches[j]
            word = m[0].casefold().replace("ё", "е")
            if word not in VALUES and word not in SCALES:
                break
            if j != begin and text[matches[j-1].end():m.start()].strip():
                break
            words.append(word)
            parsed = amount(words)
            if parsed is not None:
                latest = j, parsed
        if latest is None:
            k += 1
            continue
        j, value = latest
        a, b = matches[begin].start(), matches[j].end()
        left, right = text[max(0, a-80):a], text[b:b+80]
        has_scale = any(w in SCALES for w in words[:j-begin+1])
        is_explicit = has_scale or CURRENCY.match(right)
        purchase_intent = OFFER_BEFORE.search(left) or SHORT_OFFER.search(left) or OFFER_AFTER.search(right)
        can_write = (is_explicit or allow_bare and purchase_intent) and not UNIT.match(right)
        if can_write and not BEFORE_BARE_SCALE.search(left):
            yield a, b, str(value)
            k = j + 1
        else:
            k += 1


def transform(text, allow_bare):
    parts = []
    cursor = 0
    edges = [0]
    for a, b, digits in replacements(text, allow_bare):
        parts.extend((text[cursor:a], digits))
        edges.extend(range(cursor + 1, a + 1))
        edges.extend([None] * (len(digits) - 1) + [b])
        cursor = b
    parts.append(text[cursor:])
    edges.extend(range(cursor + 1, len(text) + 1))
    return MessageView(text, "".join(parts), edges)


def observations(data, allow_bare):
    copies, maps, indexes = [], [], []
    for i, row in enumerate(data):
        messages = json.loads(row["payload"])
        variants = [transform(m["text"], allow_bare) for m in messages]
        buyer = [v for m, v in zip(messages, variants, strict=True) if not m["side"]]
        if not any(v.original != v.transformed for v in buyer):
            continue
        chat = [dict(m, text=v.transformed) for m, v in zip(messages, variants, strict=True)]
        copies.append(dict(row, payload=json.dumps(chat, ensure_ascii=False)))
        maps.append(buyer)
        indexes.append(i)
    return copies, maps, indexes


def recover(price, buyer):
    if price == "NONE":
        return None
    choices = set().union(*(v.project(price) for v in buyer))
    if len(choices) == 1:
        original = choices.pop()
        if original != price and WORD.search(original):
            return original
    return None
