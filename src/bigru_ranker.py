"""Обучение с исходной bigru.pt: python bigru_ranker.py."""


import json
import math
import re
from collections import Counter, defaultdict
from itertools import chain
import numpy as np
import torch
from baseline import PRICE, numeric_value
from bigru import MAX_SPAN, VERTICALS, PriceBiGRU, batches, make_windows
from model import feature_rows, price_spans


def turn_text(msgs, j):
    """Числа заменяем маркером, чтобы модель училась на смысле реплик."""
    parts = []
    for k in range(max(0, j-1), min(len(msgs), j+2)):
        text = re.sub(r"<[^>]+>", " ", msgs[k]["text"].lower())
        text = re.sub(r"\d+", "#", text)
        role = "текущая" if k == j else ("продавец" if msgs[k]["side"] else "покупатель")
        parts.append(role + " " + text[:500])
    return " ".join(parts)


def dialogue_text(msgs):
    words = []
    for msg in msgs:
        role = "s" if msg["side"] else "b"
        text = re.sub(r"<[^>]+>", " ", msg["text"].lower())
        for token in re.findall(r"[а-яёa-z]+|\d+|[?!₽]", text):
            stem = f"num{min(len(token), 7)}" if token.isdecimal() else token[:5]
            words.append(role + stem)
    return " ".join(words)


@torch.no_grad()
def neural_spans(rows, checkpoint, pattern, context_model, *, windows=None, primary_logits=None):
    if primary_logits is None:
        net = PriceBiGRU(len(checkpoint["vocab"]))
        net.load_state_dict(checkpoint["weights"])
        net.eval()
    if checkpoint["vocab"] != context_model["vocab"]:
        raise ValueError("Обе BiGRU должны быть обучены с одним словарём")
    other = PriceBiGRU(len(checkpoint["vocab"]))
    other.load_state_dict(context_model["weights"])
    other.eval()
    result = [dict() for _ in rows]
    if windows is None:
        windows = make_windows(rows, checkpoint["vocab"])
    for group, words, cats, buyer in batches(windows, False):
        primary = net(words, cats, buyer) if primary_logits is None else primary_logits(group, words, cats, buyer)
        logits = primary.flatten(1)
        context_logits = other(words, cats, buyer).flatten(1)
        pairs = torch.cat([logits.topk(6).indices, context_logits.topk(6).indices], dim=1).tolist()
        matrix = logits.numpy()
        context_matrix = context_logits.numpy()
        for n, (w, ids) in enumerate(zip(group, pairs)):
            # Добавляем денежные выражения, каждому оставляем его реальную оценку BiGRU.
            starts = {a: k for k, (a, _) in enumerate(w.offsets)}
            ends = {b: k for k, (_, b) in enumerate(w.offsets)}
            for m, _ in price_spans(w.text, pattern):
                if m.start() in starts and m.end() in ends:
                    k = starts[m.start()]
                    delta = ends[m.end()] - k
                    if delta < MAX_SPAN:
                        ids.append((k+w.buyer_start)*MAX_SPAN + delta)
            for pair in set(ids):
                value = float(matrix[n, pair])
                if value < -100:
                    continue
                start, delta = divmod(pair, MAX_SPAN)
                k = start - w.buyer_start
                a, b = w.offsets[k][0], w.offsets[k + delta][1]
                key = (w.message_index, a, b)
                score = (value, float(context_matrix[n, pair]))
                if key not in result[w.row] or sum(score) > sum(result[w.row][key]):
                    result[w.row][key] = score
    return result


def make_features(rows, checkpoint, auxiliary, context_model, spans=None):
    (pattern, vectorizer, clf), turn_clf, shapes, dialogue_clf = auxiliary
    rows = [{"vertical": r["vertical"], "payload": r["payload"]} for r in rows]
    if spans is None:
        spans = neural_spans(rows, checkpoint, pattern, context_model)
    index = []
    rule_scores = [dict() for _ in rows]
    iterator = feature_rows(rows, pattern, index)
    first = next(iterator, None)
    if first is not None:
        matrix = vectorizer.transform(chain([first], iterator))
        for (i, raw), logit in zip(index, clf.decision_function(matrix)):
            rule_scores[i][raw] = max(rule_scores[i].get(raw, -100), logit)
    chats = [json.loads(row["payload"]) for row in rows]
    chat_scores = dialogue_clf.decision_function([dialogue_text(msgs) for msgs in chats])
    turns = [(i, j) for i, msgs in enumerate(chats) for j, m in enumerate(msgs) if not m["side"]]
    texts = [turn_text(chats[i], j) for i, j in turns]
    turn_scores = dict(zip(turns, turn_clf.decision_function(texts))) if texts else {}
    output = []
    for i, (row, matches, msgs) in enumerate(zip(rows, spans, chats)):
        best_neural = max((s for s, _ in matches.values()), default=-100)
        best_context = max((s for _, s in matches.values()), default=-100)
        best_rule = max(rule_scores[i].values(), default=-100)
        turn_best = defaultdict(lambda: -100)
        counts = Counter()
        amounts = {}
        for (j, a, b), (logit, _) in matches.items():
            raw = msgs[j]["text"][a:b]
            counts[raw] += 1
            turn_best[j] = max(turn_best[j], logit)
            m = PRICE.fullmatch(raw)
            if m:
                amounts[raw] = math.log10(1 + numeric_value(m))
        viable = [msgs[j]["text"][a:b] for (j, a, b), (s, _) in matches.items() if s >= best_neural - 5]
        top_amount = max((amounts.get(s, 0) for s in viable), default=0)
        last_turn = max((j for (j, _, _), (s, _) in matches.items() if s >= best_neural - 5), default=0)
        records = []
        for (j, a, b), (logit, context_logit) in matches.items():
            text = msgs[j]["text"]
            raw = text[a:b]
            rule = rule_scores[i].get(raw, -20)
            value = amounts.get(raw, 0)
            x = [logit, best_neural-logit, turn_best[j]-logit, rule,
                 max(-20, best_rule)-rule, turn_scores[i, j], value, top_amount-value,
                 raw in amounts, raw in rule_scores[i], counts[raw], len(raw),
                 sum(c.isdigit() for c in raw), len(text), a, len(text)-b,
                 j, j == last_turn, len(msgs)-j, len(matches), raw.endswith("."),
                 b < len(text) and text[b] == ".", a > 0 and text[a-1] in "-–",
                 b < len(text) and text[b] in "-–", VERTICALS.index(row["vertical"]),
                 math.log1p(shapes[re.sub(r"\d+", "#", raw.lower())]), len(raw.split()),
                 a > 0 and text[a-1].isalnum(), b < len(text) and text[b].isalnum(),
                 chat_scores[i], context_logit, best_context-context_logit]
            records.append((raw, x))
        output.append(records)
    return output


def best_prices(model, features):
    if not any(features):
        return [(0, "NONE")] * len(features)
    matrix = np.asarray([x for records in features for _, x in records], dtype=np.float32)
    probs = iter(model.predict_proba(matrix, thread_count=3)[:, 1])
    return [max(((next(probs), s) for s, _ in records), default=(0, "NONE")) for records in features]
