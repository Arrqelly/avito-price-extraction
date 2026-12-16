"""Калибровка надежности замены суммы по отдельным внутренним фолдам."""


import re
from boundaries import keeps_money
from groups import key
from baseline import PRICE


def preserves_notation(old, new):
    if old == new or old == "NONE" or new == "NONE":
        return True
    old_m = PRICE.fullmatch(old.strip(" ."))
    new_m = PRICE.fullmatch(new.strip(" ."))
    if old_m and new_m and key(old, "amount") == key(new, "amount"):
        # Уцелевшая разрядность и дробная часть помогают не сокращать исходную запись.
        old_fraction = re.search(r"[.,](\d{1,2})$", old_m["number"])
        new_fraction = re.search(r"[.,](\d{1,2})$", new_m["number"])
        if old_fraction and not new_fraction:
            return False
    if re.sub(r"\D", "", old) == re.sub(r"\D", "", new) and not keeps_money(old, new):
        return False
    return True


def guarded(reference, adjusted, enable):
    if not enable:
        return adjusted
    return [b if preserves_notation(a, b) else a for a, b in zip(reference, adjusted, strict=True)]
