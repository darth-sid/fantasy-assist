"""News rankers, one module each, exported from the package."""

from ffassistant.answering.ranking.base import Query, RankDoc, Ranker
from ffassistant.answering.ranking.bm25 import BM25Ranker
from ffassistant.answering.ranking.dense import DenseRanker
from ffassistant.answering.ranking.hybrid import HybridRanker
from ffassistant.answering.ranking.recency import RecencyRanker

__all__ = ["BM25Ranker", "DenseRanker", "HybridRanker", "Query", "RankDoc", "Ranker", "RecencyRanker"]
