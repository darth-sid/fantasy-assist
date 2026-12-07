from pydantic import BaseModel

_ROTOWIRE_BOILERPLATE = "Visit RotoWire.com for more analysis on this update."
# Roster position -> words for it; most news never says a player's position, so these are appended
# to ranking text. The side of the ball matters most; specialists add nothing.
_POSITION_TERMS = {
    "QB": "quarterback offense",
    "RB": "running back offense",
    "WR": "wide receiver offense",
    "TE": "tight end offense",
    "OL": "offensive line offense",
    "DL": "defensive line pass rush defense",
    "LB": "linebacker defense",
    "DB": "cornerback safety secondary defense",
}


class NewsItem(BaseModel):
    doc_id: str
    url: str
    source: str
    title: str
    summary: str
    published_at: str
    fetched_at: str
    raw: dict[str, str | None]

    @property
    def body(self) -> str:
        """The summary without RotoWire's trailing boilerplate."""
        return self.summary.removesuffix(_ROTOWIRE_BOILERPLATE).rstrip()


class NewsTags(BaseModel):
    doc_id: str
    player_ids: list[str]  # gsis_ids
    teams: list[str]  # team abbreviations
    positions: list[str] = []  # the tagged players' roster positions (QB, DB, ...)

    @property
    def position_text(self) -> str:
        """Words for the tagged players' positions, each word once ("cornerback safety ... defense")."""
        words: list[str] = []
        for position in self.positions:
            for word in _POSITION_TERMS.get(position, "").split():
                if word not in words:
                    words.append(word)
        return " ".join(words)


class FeedPoll(BaseModel):
    fetched: int = 0
    new: int = 0
    error: str | None = None

    @property
    def saturated(self) -> bool:
        """Every item the feed listed was new, so older ones may have dropped off it unseen."""
        return self.error is None and self.fetched > 0 and self.new == self.fetched


class IndexRun(BaseModel):
    tagged: int = 0
    embedded: int = 0
    error: str | None = None


class PollRecord(BaseModel):
    at: str  # ISO 8601 UTC, the fetched_at stamped on this poll's items
    feeds: dict[str, FeedPoll]
    index: IndexRun
