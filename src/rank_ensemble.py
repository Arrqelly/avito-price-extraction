"""Проверка устойчивости выбора суммы между запусками RankNet."""


import json
import numpy as np
from ranknet_discount_experiment import FEATURES, MODEL, discount_features


def add_discount(data, records, offsets):
    signals = discount_features(data, records, offsets)
    weights = json.loads(MODEL.read_text(encoding="utf-8"))["weights"]
    return signals @ np.asarray([weights[name] for name in FEATURES], dtype=np.float32)
