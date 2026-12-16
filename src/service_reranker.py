"""Выбор цены или NONE для услуг по роли суммы и её источнику."""


from baseline import PRICE, numeric_value


def money(text):
    match = PRICE.fullmatch(text.strip(" ."))
    if not match:
        return None
    return numeric_value(match), match["currency"] == "$", not (match["scale"] or match["currency"])


def corresponds(a, b):
    if a is None or b is None or a[1] != b[1]:
        return False
    x, _, xb = a
    y, _, yb = b
    return x == y or xb and not yb and 2 <= x <= 999 and x * 1000 == y or yb and not xb and 2 <= y <= 999 and y * 1000 == x


def matches(chat):
    return [[(m.start(), m.end(), money(m[0])) for m in PRICE.finditer(turn["text"])] for turn in chat]
