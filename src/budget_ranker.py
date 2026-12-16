"""Контекст цены поверх BiGRU. Запуск: python budget_ranker.py [--predict]."""


import json
import re
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from bigru_ranker import best_prices


CHECKPOINT = Path("budget_ranker.joblib")


SPACES = re.compile(r"\s+")


MARKERS = {
    "budget": r"бюджет|располага|на руках|уложи|потолок|по карману|можем набрать|рассчитыва|готов\w* (?:дать|платить|заплатить)",
    "offer": r"уступ|договори|торг|отдадите|заберу|закажу|приобрел|куплю|давайте|готовы на",
    "reject": r"дорог[оав]|дороговат|не готов|не устро|не потян|не можем|не рассматрива",
    "ask_budget": r"сколько.{0,30}(?:заплатить|платить|дадите)|какой.{0,20}бюджет|на как\w+\s+(?:цену|сумму).{0,20}рассчитыва",
    "ask_price": r"сколько стоит|какая стоимость|какая цена|какие расценки",
    "rate": r"(?:за|в)\s+(?:час|день|сутки|минут|штуку|квадрат|слайд)|почасов|за метр|прайс|тариф|расцен",
    "quote": r"(?:мне|нам|там|тут|друг\w+).{0,30}(?:предложил|сказал|озвучил|насчитал)|заказывал|покупал|наш[её]л|обошл|у других",
    "sell": r"продана|продал[аи]?|уехал[ао]?|отдам|не отдам|готов\w* продать|на выкуп|продаю",
    "ask_sell": r"минимальн\w* (?:цена|сумма)|ниже какой|крайняя цена|сколько хотите|рассмотрите продажу",
    "spec": r"пробег|тн вэд|артикул|модель|комплект|год выпуска|квадрат|метров|размер",
    "extra": r"скидк|доплат|доставк|ремонт",
}


MARKERS = {name: re.compile(pattern, re.I) for name, pattern in MARKERS.items()}


BUDGET_BEFORE = re.compile(
    r"(?:бюджет|располага\w*(?:\s+около)?|потолок|ближе к|на руках|"
    r"рассчитыва\w* на|готов\w* (?:дать|платить|на)|варианты на)"
    r"\s*[:=]?\s*(?:\d+\s*[-–—]\s*)?$"
)


BUDGET_AFTER = re.compile(
    r"^\s*[,.-]?\s*(?:бюджет|потолок|можем набрать|уложи\w*|это край)(?!\w)"
)


def normalize(text):
    text = re.sub(r"<[^>]+>|\\u[0-9a-f]{4}", " ", text.lower())
    return SPACES.sub(" ", re.sub(r"\d+", "#", text)).strip()


def context_record(messages, j, begin, end):
    text = messages[j]["text"]
    before, after = normalize(text[:begin][-180:]), normalize(text[end:][:180])
    raw = text[begin:end]
    prev_seller = next((normalize(m["text"]) for m in reversed(messages[:j]) if m["side"]), "")
    next_seller = next((normalize(m["text"]) for m in messages[j+1:] if m["side"]), "")
    speaker = normalize(text)
    nearby = before[-95:] + " <сумма> " + after[:95]
    context = f"{before} <сумма> {after} | до {prev_seller[-160:]} | после {next_seller[:120]}"
    flags = [bool(pattern.search(part)) for part in (nearby, prev_seller[-400:])
             for pattern in MARKERS.values()]
    flags.extend([
        bool(re.search(r"#\s*[-–—]\s*$", before)),
        bool(re.match(r"^[-–—]\s*#", after)),
        bool(re.match(r"^(?:шт|кг|см|мм|час|мес|мин|соток|%|год)\b", after)),
        bool(re.search(r"(?:дорого|не готов|многовато|перебор)", after[:32])),
        bool(re.search(r"(?:бюджет|предел|потолок|максимум)", after[:36])),
        bool(re.search(r"(?:около|располагаю|ближе к|на руках)\s*$", before)),
        bool(re.search(r"^#\s+[^#]+#\s+[^#]+#", speaker)),
        not before and not after.strip("!?., "),
    ])
    return raw, context, flags


def contexts(rows, positions):
    output = []
    for row, matches in zip(rows, positions):
        messages = json.loads(row["payload"])
        output.append([context_record(messages, j, start, end) for j, start, end in matches])
    return output


def enrich(rows, base, data, model):
    texts = [f"{r['vertical']} {t}" for r, records in zip(rows, data) for _, t, _ in records]
    if not texts:
        return base
    logits = iter(model.decision_function(texts))
    enriched = []
    for items, records in zip(base, data):
        if [raw for raw, _ in items] != [raw for raw, _, _ in records]:
            raise ValueError("Порядок фрагментов не совпадает. Пересоберите признаки BiGRU.")
        values = [next(logits) for _ in records]
        best = max(values, default=0.0)
        enriched.append([(raw, x + [z, best-z] + flags)
                         for (raw, x), (_, _, flags), z in zip(items, records, values)])
    return enriched


def explicit_budget(messages, raw):
    for msg in messages:
        if msg["side"]:
            continue
        text = msg["text"]
        for match in re.finditer(re.escape(raw), text):
            before = text[max(0, match.start()-110):match.start()].lower()
            after = text[match.end():match.end()+70].lower()
            if not re.match(r"^\d|^\s*(?:тыс|₽|руб|млн)", after):
                if BUDGET_BEFORE.search(before) or BUDGET_AFTER.match(after):
                    return True
    return False


def service_options(model, rows, features):
    matrix = np.asarray([x for items in features for _, x in items], dtype=np.float32)
    if not len(matrix):
        return [[] for _ in rows]
    logits = iter(logit(model.predict_proba(matrix, thread_count=3)[:, 1]))
    result = []
    for row, items in zip(rows, features):
        messages = json.loads(row["payload"])
        cues = {raw: explicit_budget(messages, raw) for raw in dict.fromkeys(s for s, _ in items)}
        result.append([(float(next(logits)), raw, cues[raw]) for raw, _ in items])
    return result


def service_best(options, boost):
    return [max(((float(expit(z + boost * cue)), raw) for z, raw, cue in items),
                default=(0.0, "NONE")) for items in options]


def previous_pipeline(rows, base, spans, old, budget):
    old_ranker = old[0]
    ranker, cuts, model, (boost, service_cut) = budget
    ranked = best_prices(ranker, enrich(rows, base, contexts(rows, spans), model))
    cut_values = [cuts[r["vertical"]] for r in rows]
    service = [i for i, r in enumerate(rows) if r["vertical"] == "Services"]
    options = service_options(old_ranker, [rows[i] for i in service], [base[i] for i in service])
    for i, result in zip(service, service_best(options, boost)):
        ranked[i], cut_values[i] = result, service_cut
    return ranked, cut_values
