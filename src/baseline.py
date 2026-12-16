"""Baseline для извлечения цены покупателя. Запуск из папки с CSV: python baseline.py"""


import re


THOUSANDS = r"тысяч(?:а|и|у)?|тыщ|тыс|т\.?[ ]?р|[ткk]"


MILLIONS = r"миллион(?:а|ов)?|лям(?:а|ов)?|млн|мил|мл|кк"


CURRENCY = r"руб(?:лей|ля|ль)?|р|₽|\$"


PRICE = re.compile(
    rf"(?<![\w#.,:])(?P<number>\d+(?:[ \u00a0.,]\d{{3}})*(?:[.,]\d+)?)"
    rf"(?:[ \u00a0]*(?P<scale>{MILLIONS}|{THOUSANDS})(?!\w))?"
    rf"(?:[ \u00a0]*(?P<currency>{CURRENCY})(?!\w))?(?!\w)",
    re.I,
)


OFFER_BEFORE = re.compile(
    r"\b(?:за|до|бюджет(?:ом)?|максимум|потолок|предложить|предлагаю|"
    r"дам|даю|давай(?:те)?|на руках|рассчитыва[юл] на|готов дать)\s*[:—-]?\s*$", re.I
)


OFFER_AFTER = re.compile(
    r"^\s*[,—-]?\s*(?:сегодня\s+)?(?:не\s+)?(?:забер[уы]|возьму|куплю|"
    r"готов|устроит|интересно|наличными|договоримся|отда(?:дите|шь|м)|"
    r"продадите|продашь|уступите|рассмотрите|согласны)", re.I
)


def numeric_value(match):
    number = re.sub(r"\s", "", match["number"])
    # В объявлениях 200.000 и 1.400.000 обычно записывают с разделителями тысяч.
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", number) and not match["scale"]:
        number = re.sub(r"[.,]", "", number)
    else:
        parts = re.split(r"[.,]", number)
        if len(parts) > 1:
            number = "".join(parts[:-1]) + "." + parts[-1]
    scale = match["scale"]
    multiplier = 1
    if scale:
        multiplier = 1_000_000 if re.fullmatch(MILLIONS, scale, re.I) else 1_000
    return float(number) * multiplier
