from pydantic import BaseModel

_ROTOWIRE_BOILERPLATE = "Visit RotoWire.com for more analysis on this update."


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
