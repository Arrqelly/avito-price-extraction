"""Контрольный эксперимент с регуляризацией исходного RankNet."""


from pathlib import Path
from torch import nn
import bigru_pairwise as pair


MODEL = Path("regularized_ranknet.pt")


def build(size, seed, mode):
    # Сохраняем те же начальные веса линейных слоёв, что и у исходной модели.
    original = pair.network(size, seed)
    if mode.startswith("layer"):
        norm = nn.LayerNorm(64)
    elif mode.startswith("batch"):
        norm = nn.BatchNorm1d(64)
    else:
        norm = nn.Identity()
    dropout = 0.1 if mode == "layer10" else 0.2
    return nn.Sequential(original[0], norm, nn.GELU(), nn.Dropout(dropout), *original[3:])
