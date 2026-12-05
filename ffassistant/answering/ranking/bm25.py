"""Stemmed BM25 ranking (bm25s + PyStemmer)."""

from __future__ import annotations

import logging

import bm25s
import Stemmer

from ffassistant.answering.ranking.base import Query, RankDoc, Ranker
from ffassistant.config import NewsConfig

_log = logging.getLogger(__name__)

_STEMMER = Stemmer.Stemmer("english")


def _tokenize(texts: str | list[str], return_ids: bool = True):
    return bm25s.tokenize(
        texts, stopwords="en", stemmer=_STEMMER, return_ids=return_ids, show_progress=False
    )


class BM25Ranker(Ranker):
    """Stemmed BM25 indexed over the whole corpus; scores read for candidates, zeros dropped.
    Queries with the keyword templates (news.query_team / query_opponent)."""

    name = "bm25"

    def __init__(self, corpus: list[RankDoc], cfg: NewsConfig):
        super().__init__(corpus)
        self._templates = {"team": cfg.query_team, "opponent": cfg.query_opponent}
        self._retriever = bm25s.BM25()
        if corpus:
            self._retriever.index(_tokenize([doc.text for doc in corpus]), show_progress=False)

    def _text(self, query: Query) -> str:
        text = query.fill(self._templates[query.bucket])
        _log.debug("%s %s query: %s", self.name, query.bucket, text)
        return text

    def score(self, query: Query, candidates: list[RankDoc]) -> list[tuple[RankDoc, float]]:
        if not candidates:
            return []
        query_tokens = _tokenize(self._text(query), return_ids=False)[0]
        scores = dict(
            zip((doc.doc_id for doc in self.corpus), self._retriever.get_scores(query_tokens))
        )
        return [(doc, float(scores[doc.doc_id])) for doc in candidates if scores[doc.doc_id] > 0]
