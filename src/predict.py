"""Извлекает максимальную предложенную покупателем цену из каждого диалога."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import logit

import bigru_pairwise as pair
import regularized_ranknet as ranknet
import service_actions
import service_direction
import service_followup
import service_notation_recovery
import service_sequence
from candidate_features import inference_features
from common import evaluate, macro, predictions
from groups import key
from model import read_csv
from rank_ensemble import add_discount
from ranknet_nonprice_experiment import question_penalty
from ranknet_selection import amount_questions
from robust_thresholds import guarded
from runtime import WEIGHTS
from selective_correction import apply, probabilities, proposals
from service_commitment import proposals as commitments
from service_review import VETO
from shared import cat_logits
from spelled_secure import strong
from submission import load_models, reference


def candidate_pack(data, models):
    base_ranker, budget = models["ranker"], models["budget"]
    records, accepted = pair.inference_records(data, models["original"], models["context"], base_ranker, budget)
    encoded = pair.encode(data, records)
    net = ranknet.build(encoded[1].size(1), 44, "layer10")
    net.load_state_dict(models["ranknet"])
    rank = pair.candidate_scores(net, encoded[1]) - question_penalty() * amount_questions(data, records)
    rank += add_discount(data, records, encoded[2])

    context_ranker, thresholds, context, (boost, service_cut) = budget
    words, offsets, matrix = inference_features(data, records, context=context)
    if not np.array_equal(encoded[2], offsets):
        raise ValueError("Не совпадают границы групп кандидатов")
    pack = dict(words=words, offsets=offsets, matrix=matrix)
    cat = cat_logits(data, pack, context_ranker, base_ranker[0], boost)
    thresholds = {**thresholds, "Services": service_cut}
    cuts = np.asarray([logit(thresholds[row["vertical"]]) for row in data], dtype=np.float32)
    return records, accepted, encoded, pack, rank, cat, cuts


def score_prices(data, models, settings, prepared=None):
    if prepared is None:
        prepared = candidate_pack(data, models)
    records, accepted, encoded, pack, rank, cat, cuts = prepared
    prior = reference(data, records, rank, accepted, pack["offsets"], encoded, models["boundaries"])
    candidates = proposals(data, records, pack, rank, cat, cuts)
    chance = probabilities(models["corrector"], candidates[0], "boosted")
    thresholds, protect = settings["notation"]
    outputs = {}
    for cut in set(thresholds.values()):
        changed = apply(data, records, candidates, chance, prior, cut, "switch")
        outputs[cut] = guarded(prior, changed, protect)
    return [outputs[thresholds[row["vertical"]]][i] for i, row in enumerate(data)]


def service_prices(data, initial, prepared):
    records, _, _, pack, rank, cat, cuts = prepared
    cases = service_actions.prepare(data, pack, records, rank, cat, cuts, initial)
    anchors = dict.fromkeys(service_actions.ANCHORS, 4.5)
    checked = service_actions.apply(initial, cases, VETO | {"other_price"}, anchors)
    for i, raw, distance in commitments(data, records, pack, rank, cat, cuts, initial):
        if data[i]["vertical"] == "Services" and checked[i] == "NONE" and distance <= .7:
            checked[i] = raw

    wider_options = service_followup.collect(data, pack, records, rank, cat, cuts, checked)
    wider, _ = service_followup.select(checked, wider_options, dict.fromkeys(service_followup.ORDINAL, 2.8), False)
    prior, _ = service_direction.apply(data, wider, service_direction.BASE | {"reverse_sale", "explicit_reverse_sale"})

    sequence_options = service_sequence.collect(data, pack, records, rank, cat, cuts, prior)
    sequence_policy = dict.fromkeys(("placed_order", "confirmed_booking", "agreed_counter"), 4.5)
    sequence, _ = service_sequence.apply(prior, sequence_options, sequence_policy)
    notation, _ = service_notation_recovery.recover(data, prior, {"colloquial_scale", "digit_groups"})
    result = prior.copy()
    for i, (a, b) in enumerate(zip(sequence, notation, strict=True)):
        if prior[i] != "NONE":
            continue
        prices = {a, b} - {"NONE"}
        if len(prices) == 1:
            new = prices.pop()
            if key(new, "amount") != key(checked[i], "amount"):
                result[i] = new
    return result


def predict(data, models, settings):
    active = [i for i, row in enumerate(data) if any(
        not msg["side"] and msg["text"].strip() for msg in json.loads(row["payload"])
    )]
    answer = ["NONE"] * len(data)
    if not active:
        return answer
    sample = [data[i] for i in active]
    pack = candidate_pack(sample, models)
    initial = score_prices(sample, models, settings, pack)

    def normalized_scores(chats):
        return score_prices(chats, models, settings)

    with_words = strong(sample, initial, normalized_scores, rescue=True)
    output = service_prices(sample, with_words, pack)
    for i, result in zip(active, output, strict=True):
        answer[i] = result
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Путь к test.csv или val.csv")
    parser.add_argument("--output", type=Path, default=Path("answer.csv"), help="Путь к выходному CSV")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Выходной файл уже существует: {args.output}")
    data = read_csv(args.input)
    if not data:
        parser.error("Во входном CSV нет диалогов")
    if any(not row["chat_id"] for row in data) or len({row["chat_id"] for row in data}) != len(data):
        parser.error("Во входном CSV нужны уникальные непустые chat_id")
    settings = json.loads((WEIGHTS / "robust_thresholds.json").read_text(encoding="utf-8"))
    torch.set_num_threads(3)
    print(f"Диалогов для обработки: {len(data)}", flush=True)
    with torch.inference_mode():
        answer = predict(data, load_models(), settings)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    predictions(args.output, data, answer)
    print(f"{args.output}: {len(answer)} ответов")
    if all("target" in row for row in data):
        scores = evaluate(data, answer)
        print(f"Macro-F1: {macro(scores):.8f}")
        for vertical, values in scores.items():
            print(f"{vertical}: {values['f1']:.8f}")


if __name__ == "__main__":
    main()
