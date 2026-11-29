"""Stemmed BM25 ranking (bm25s + PyStemmer)."""

from __future__ import annotations

import bm25s
import Stemmer

from ffassistant.answering.ranking.base import RankDoc, Ranker, ordered

_STEMMER = Stemmer.Stemmer("english")


def _tokenize(texts: str | list[str], return_ids: bool = True):
    return bm25s.tokenize(
        texts, stopwords="en", stemmer=_STEMMER, return_ids=return_ids, show_progress=False
    )


class BM25Ranker(Ranker):
    """Stemmed BM25 indexed over the whole corpus; scores read for candidates, zeros dropped."""

    def __init__(self, corpus: list[RankDoc]):
        super().__init__(corpus)
        self._retriever = bm25s.BM25()
        if corpus:
            self._retriever.index(_tokenize([doc.text for doc in corpus]), show_progress=False)

    def rank(self, query: str, candidates: list[RankDoc]) -> list[tuple[RankDoc, float]]:
        if not candidates:
            return []
        query_tokens = _tokenize(query, return_ids=False)[0]
        scores = dict(
            zip((doc.doc_id for doc in self.corpus), self._retriever.get_scores(query_tokens))
        )
        return ordered(
            [(doc, float(scores[doc.doc_id])) for doc in candidates if scores[doc.doc_id] > 0]
        )
