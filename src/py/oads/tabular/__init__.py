"""Tabular datasets: fixed-width numeric feature matrices with class indices or numeric targets.

Every loader uploads a [N, F] f32 feature matrix and a [N] f32 label
matrix, so per-sample slices collate to [B, F] batches through `oa.data`.
Packs arrive unsplit; partition with `oa.data.random_split`.
"""

from .adult import Adult
from .covertype import Covertype
from .efron_morris75 import EfronMorris75
from .forest_fires import ForestFires
from .german_credit import GermanCredit
from .iris import Iris
from .movielens_100k import Movielens100k
from .movielens_1m import Movielens1m
from .penguins import Penguins
from .titanic import Titanic
from .wine_quality_red import WineQualityRed
from .wine_quality_white import WineQualityWhite

__all__ = ["Adult", "Covertype", "EfronMorris75", "ForestFires", "GermanCredit", "Iris", "Movielens100k", "Movielens1m", "Penguins", "Titanic", "WineQualityRed", "WineQualityWhite"]
