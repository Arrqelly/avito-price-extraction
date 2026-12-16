"""Выбор числовой суммы с объединением разных её записей и класса NONE."""


from baseline import PRICE, numeric_value


NONE = ("NONE",)


def key(raw, mode):
    if raw == "NONE":
        return NONE
    if mode == "literal":
        return ("text", raw)
    m = PRICE.fullmatch(raw.strip(" ."))
    if m:
        return ("amount", "$" if m["currency"] == "$" else "₽", round(numeric_value(m), 8))
    return ("text", raw.casefold())
