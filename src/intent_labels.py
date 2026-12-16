"""Слабая разметка роли числа. Правила видят только текст и позицию кандидата."""


import re
from baseline import PRICE


CLASSES = ("offer", "budget", "quote", "reject", "question", "rate", "extra", "quantity")


IGNORE = -100


def intent(text, a, b):
    """Вернуть класс однозначного упоминания либо IGNORE для спорных случаев."""
    raw = text[a:b]
    if not PRICE.fullmatch(raw):
        return IGNORE
    left = text[max(0, a-80):a].lower().replace("ё", "е").strip()
    right = text[b:b+80].lower().replace("ё", "е").strip()
    # Не размечаем укороченный вариант той же суммы второй раз.
    if (a and text[a-1].isalnum()) or (b < len(text) and text[b].isdigit()):
        return IGNORE
    if re.match(r"^(?:тыс\w*|тыщ\w*|млн|руб\w*|[рктk])\b|^₽|^[.,]\d", right):
        return IGNORE
    if re.search(r"\d[.,]$", left):
        return IGNORE
    left = left.rstrip(" :–—-=")
    right = right.lstrip(" ,.–—-")
    if re.match(r"(?:см|км|мм|мл|кг|кв|шт\w*|метр\w*|час\w*|дн\w*|недел\w*|минут\w*|"
                r"соток|человек\w*|лет|год\w*|штук\w*|лс|гб|квт|мест\w*)\b|%", right):
        return "quantity"
    if re.search(r"\b(?:скидк\w*|доплат\w*|доставк\w*|скин\w*|сброс\w*)"
                 r"(?:\s+(?:на|за|в|будет|составит))?$", left) or re.match(
                 r"(?:скидк\w*|доплат\w*|за доставку)\b", right):
        return "extra"
    if re.search(r"\b(?:мне|нам|там|другие|другой|другом|мастер|сервисе)\b[^.!?,\d]{0,28}"
                 r"(?:предложил\w*|насчитал\w*|сказал\w*|озвучил\w*|оценил\w*|дела\w*)"
                 r"(?:\s+за)?$|\b(?:нашел|нашла|нашли|покупал\w*|заказывал\w*|"
                 r"брали|брал|брала|обошл\w*|у других|в объявлении)(?:\s+за)?$", left):
        return "quote"
    if re.match(r"(?:(?:это|мне|для меня|очень|слишком|уже|будет)\s+){0,4}"
                r"(?:дорог\w*|многовато|перебор|не потяну|не готов\w*|не устраивает)", right):
        return "reject"
    if re.search(r"\bбюджет на услугу (?:от|до)$", left):
        return "budget"
    if re.search(r"\b(?:бюджет\w*|предел|потолок|максимум|на руках|располагаю|"
                 r"рассчитыва\w*|уложиться|могу потратить|не более|не больше)"
                 r"(?:\s+(?:в|на|до|около|у меня|примерно|только)){0,2}$", left) or re.match(
                 r"(?:мой бюджет|бюджет|максимум|это (?:мой )?предел)\b", right):
        return "budget"
    if re.search(r"\bне (?:готов\w*|заберу|куплю|возьму)(?: за)?$", left):
        return IGNORE
    if re.search(r"\b(?:предлагаю|могу дать|готов\w* (?:дать|купить|заплатить)|"
                 r"давайте|куплю|заберу|возьму|сделаете|уступите|отдадите|продадите)"
                 r"(?:\s+за)?$", left) or re.match(
                 r"(?:(?:сегодня|сразу|завтра|сейчас|сможете)\s+)?(?:заберу|заберем|возьму|"
                 r"куплю|сделаете|отдадите|уступите|продадите|договоримся|устроит|готов взять)\b", right):
        return "offer"
    if re.match(r"(?:за|в|/)\s*(?:час|день|сутки|месяц|минут\w*|кв|метр|штуку|км|шт|м2|слайд)\b", right):
        return "rate"
    if re.match(r"(?:это )?(?:за что|за сколько|что входит|что будет)", right):
        return "question"
    if re.match(r"(?:это )?(?:за все|за одного|с человека)", right) and "?" in right[:30]:
        return "question"
    if re.fullmatch(r"(?:здравствуйте[!, ]*|добрый день[!, ]*|привет[!, ]*|а )?за", left) and right.startswith("?"):
        return "offer"
    if re.search(r"\b(?:стоит|цена|стоимость|расценки|у вас|выйдет|получается)$", left) and "?" in right[:30]:
        return "question"
    return IGNORE
