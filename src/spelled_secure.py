"""Контекстная проверка восстановленных сумм прописью."""


import re
from spelled_amounts import observations, recover


BUY = re.compile(r"^\W*(?:(?:я|мы|могу|можем|смогу|сможем|сразу|завтра|сегодня)\s+){0,4}"
                 r"(?:куплю|купим|возьму|возьмем|возьмём|заберу|заберем|заберём|"
                 r"заплачу|заплатим|договоримся|подойдет|подойдёт|"
                 r"уложусь|уложимся|уложиться)\b", re.I)


LIMIT = re.compile(r"\b(?:бюджет|потолок|максимум|предел|не больше|не более|"
                   r"в пределах|на руках|располагаю|рассчитываю|готов\w*\s+(?:заплатить|дать|купить)|"
                   r"предлагаю|могу (?:дать|предложить))\s*(?:(?:за|в|около|до|примерно)\s+)?[:—-]?\s*$", re.I)


DENIAL = re.compile(r"\bне\s+(?:готов\w*|куплю|возьму|заберу|заплачу|уложусь)\b", re.I)


EXCHANGE = re.compile(r"\b(?:обмен\w*|махн[её]мся|поменя\w*|бартер|доплат\w*)\b|\bвы\s+мне\b.*\bя\s+вам\b", re.I)


def explicit(text, a, b):
    head, tail = text[max(0, a-100):a], text[b:b+80]
    return bool((LIMIT.search(head) or BUY.search(tail)) and not DENIAL.search(head[-65:])
                and not EXCHANGE.search(text))


def strong(data, prior, score, *, rescue):
    variants, maps, ids = observations(data, True)
    if not ids:
        return prior.copy()
    result = prior.copy()
    for i, normalized, buyer in zip(ids, score(variants), maps, strict=True):
        x = recover(normalized, buyer)
        if x is None:
            continue
        old = prior[i]
        if old != "NONE":
            # Расширяем выбранный фрагмент внутри одной денежной фразы.
            if re.match(re.escape(old) + r"\b", x, flags=re.I):
                result[i] = x
            continue
        if rescue and any(explicit(v.original, *m.span()) for v in buyer
                          for m in re.finditer(r"(?<!\w)" + re.escape(x) + r"(?!\w)", v.original)):
            result[i] = x
    return result
