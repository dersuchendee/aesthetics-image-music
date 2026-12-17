"""Tests for the Are.na collector (arena/collect.py), offline against a fake v3 API.

Checks the promises made to Are.na (request caps, interval, user-agent, stop on
429, nothing fetched twice) and that output tables carry no user ids or names.
"""
import csv
import json
import os
import sys
import urllib.parse

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "arena"))

import collect  # noqa: E402

TOKEN = "secret-token-xyz"
KEY = b"k" * 64


class Clock:
    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def channel(cid, title, blocks=50, visibility="public"):
    return {"id": cid, "type": "Channel", "slug": f"ch-{cid}", "title": title, "state": "available",
            "visibility": visibility, "counts": {"blocks": blocks},
            "owner": {"id": 987600 + cid, "type": "User", "name": f"Real Name {cid}", "slug": f"real-user-{cid}"}}


class FakeAPI:
    """Answers /search, /channels/{id}/contents and /blocks/{id}/connections like the v3 API."""

    SEARCH = {
        "Cottagecore": [channel(7, "goblincore x cottagecore"), channel(1, "cottagecore"),
                        channel(2, "Cottage Core moodboard", visibility="closed"), channel(3, "farmcore"),
                        channel(4, "cottagecore secret", visibility="private"),
                        channel(5, "cottagecore tiny", blocks=3), channel(6, "spring")],
        "Goblincore": [channel(7, "goblincore x cottagecore"), channel(11, "#goblincore"),
                       channel(12, "goblincore 2"), channel(13, "Goblincore aesthetic")],
        "Gothic": [channel(21, "gothic"), channel(22, "gothic architecture")],
        "Emo": [channel(31, "memories"), channel(32, "emotional")],
    }
    ITEMS_PER_CHANNEL = 250

    def __init__(self, status=None):
        self.calls, self.status = [], status

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        if self.status:
            return self.status, {"Retry-After": "37"}, "error"
        u = urllib.parse.urlparse(url)
        q = dict(urllib.parse.parse_qsl(u.query))
        parts = u.path.split("/")[2:]
        if parts == ["search"]:
            data = self.SEARCH.get(q["query"], [])
            return 200, {}, {"data": data, "meta": {"total_count": len(data), "has_more_pages": False}}
        if parts[0] == "channels" and parts[2] == "contents":
            cid, page, per = int(parts[1]), int(q["page"]), int(q["per"])
            items = []
            for i in range((page - 1) * per, min(page * per, self.ITEMS_PER_CHANNEL)):
                bid = cid * 1000 + i
                items.append({"id": bid, "type": "Image" if i % 2 == 0 else "Text", "title": f"b{bid}",
                              "created_at": "2024-01-01T00:00:00Z",
                              "user": {"id": 987650 + i % 7, "type": "User", "name": f"Real Name u{i % 7}"},
                              "source": {"url": f"https://example.org/{bid}", "provider": {"name": "Example.org"}},
                              "image": {"src": f"https://cdn.example/{bid}.jpg", "filename": f"{bid}.jpg"},
                              "connection": {"id": bid, "position": i + 1, "pinned": False,
                                             "connected_at": "2024-02-02T00:00:00Z",
                                             "connected_by": {"id": 987660 + i % 5, "type": "User",
                                                              "name": f"Real Name c{i % 5}", "slug": "real-user-c"}}})
            more = page * per < self.ITEMS_PER_CHANNEL
            return 200, {}, {"data": items, "meta": {"has_more_pages": more, "total_count": self.ITEMS_PER_CHANNEL}}
        if parts[0] == "blocks" and parts[2] == "connections":
            data = [channel(1, "cottagecore"), channel(99, "spring mood", visibility="closed"),
                    channel(98, "my private stuff", visibility="private")]
            return 200, {}, {"data": data, "meta": {"total_count": 3, "has_more_pages": False}}
        return 404, {}, "not found"


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "DATA", str(tmp_path / "arena"))
    monkeypatch.setattr(collect, "RAW", str(tmp_path / "arena" / "raw"))
    os.makedirs(tmp_path / "arena" / "raw")
    return tmp_path / "arena"


def client(api, clock=None, **kw):
    clock = clock or Clock()
    return collect.Client(token=TOKEN, contact="me@example.org", transport=api,
                          sleep=clock.sleep, clock=clock.now, **kw)


@pytest.mark.parametrize("title,labels,expected", [
    ("cottage core moodboard", ["Cottagecore"], "Cottagecore"),
    ("#cottagecore", ["Cottagecore"], "Cottagecore"),
    ("Y2K web", ["Y2K"], "Y2K"),
    ("dark_academia", ["Dark Academia"], "Dark Academia"),
    ("farmcore", ["Cottagecore", "Farmcore"], "Farmcore"),
    ("memories", ["Emo"], None),
    ("goth", ["Gothic"], None),
    ("Frutiger Aero ✨", ["Frutiger Aero"], "Frutiger Aero"),
])
def test_title_match(title, labels, expected):
    assert collect.title_match(title, labels) == expected


@pytest.mark.parametrize("title,label,expected", [
    ("Cottage Core moodboard", "Cottagecore", True),
    ("Y2K Aesthetic", "Y2K", True),
    ("CHRISTMAS '23", "Christmas", True),
    ("Industrial Goods", "Industrial", False),
    ("Alternative Education", "Alternative", False),
    ("goblincore x cottagecore", "Cottagecore", False),
])
def test_named_after(title, label, expected):
    assert collect.named_after(title, label) == expected


def test_client_interval_cache_and_headers(dirs):
    api, clock = FakeAPI(), Clock()
    c = client(api, clock, max_requests=10)
    c.get("/search", query="Gothic", type="Channel")
    c.get("/search", query="Emo", type="Channel")
    c.get("/search", query="Gothic", type="Channel")
    assert len(api.calls) == 2
    assert clock.sleeps == [collect.MIN_INTERVAL]
    headers = api.calls[0][1]
    assert headers["User-Agent"] == ("aesthetics-kg-research/0.1 (https://github.com/<repository>"
                                     "; me@example.org)")
    assert headers["Authorization"] == f"Bearer {TOKEN}"
    for f in os.listdir(collect.RAW):
        assert TOKEN not in open(os.path.join(collect.RAW, f)).read()


def test_budget_offline_and_errors(dirs):
    c = client(FakeAPI(), max_requests=1)
    c.get("/search", query="Gothic")
    with pytest.raises(collect.Stop, match="budget"):
        c.get("/search", query="Emo")
    with pytest.raises(collect.Stop, match="not cached"):
        client(FakeAPI(), offline=True).get("/search", query="Emo")

    api = FakeAPI(status=429)
    with pytest.raises(collect.Stop, match="429"):
        client(api, max_requests=5).get("/blocks/1/connections")
    assert len(api.calls) == 1 and not client(api).is_cached("/blocks/1/connections")

    with pytest.raises(collect.Stop, match="403"):
        client(FakeAPI(status=403), max_requests=5).get("/search", query="x")
    api = FakeAPI(status=404)
    c = client(api, max_requests=5)
    assert c.get("/channels/5/contents") is None and c.get("/channels/5/contents") is None
    assert len(api.calls) == 1


def test_select_strata_and_fill(dirs, monkeypatch):
    rows = [{"slug": s, "label": s, "alt_labels": "[]", "pool_images": 0, "stratum": st, "search_total": 0,
             "matching_channels": n, "matching_blocks": 0, "named_channels": n, "named_blocks": 0,
             "example_titles": "[]"}
            for s, st, n in [("a", "commons", 9), ("b", "commons", 2), ("c", "other", 8),
                             ("d", "other", 7), ("e", "other", 6), ("f", "other", 5)]]
    collect.write_csv(os.path.join(collect.DATA, "discovery.csv"), rows)
    monkeypatch.setattr(collect, "PER_STRATUM", 2)
    collect.select()
    chosen = {r["slug"] for r in csv.DictReader(open(os.path.join(collect.DATA, "selection.csv")))
              if r["selected"] == "True"}
    # b has too few channels, so the commons stratum's free slot goes to the next best other one
    assert chosen == {"a", "c", "d", "e"}

    monkeypatch.setattr(collect, "EXCLUDED", {"c"})
    monkeypatch.setattr(collect, "INCLUDED", {"f"})
    collect.select()
    rows = {r["slug"]: r for r in csv.DictReader(open(os.path.join(collect.DATA, "selection.csv")))}
    # c is left out, f is added by hand ahead of d and e; the free commons slot goes to the best one left
    assert {s for s, r in rows.items() if r["selected"] == "True"} == {"a", "d", "e", "f"}
    assert rows["c"]["selection_note"].startswith("excluded") and rows["f"]["selection_note"] == "included by hand"


def test_pipeline_caps_pseudonyms_and_rerun(dirs, monkeypatch):
    for name, value in (("PER_STRATUM", 1), ("CHANNELS_PER_AESTHETIC", 2), ("CONTENTS_PAGES", 2),
                        ("BLOCKS_PER_CHANNEL", 3)):
        monkeypatch.setattr(collect, name, value)
    aesthetics = [{"slug": "cottagecore", "label": "Cottagecore", "alt_labels": ["Farmcore"], "pool_images": 10},
                  {"slug": "gothic", "label": "Gothic", "alt_labels": [], "pool_images": 8},
                  {"slug": "goblincore", "label": "Goblincore", "alt_labels": [], "pool_images": 0},
                  {"slug": "emo", "label": "Emo", "alt_labels": [], "pool_images": 0}]
    api = FakeAPI()
    collect.discover(client(api), aesthetics)
    assert len(api.calls) == 4
    disc = {r["slug"]: r for r in csv.DictReader(open(dirs / "discovery.csv"))}
    assert disc["cottagecore"]["matching_channels"] == "4"   # 7, 1, 2, 3 (farmcore); not private, tiny, spring
    assert disc["cottagecore"]["named_channels"] == "3"      # not 7 "goblincore x cottagecore"
    assert disc["emo"]["matching_channels"] == "0"
    collect.select()

    api = FakeAPI()
    c = client(api)
    collect.collect(c, KEY)
    channels = list(csv.DictReader(open(dirs / "channels.csv")))
    links = list(csv.DictReader(open(dirs / "channel_aesthetic.csv")))
    assert {r["channel_id"] for r in channels} == {"1", "2", "11", "12"}   # named channels first, by rank
    assert {(r["aesthetic"], r["channel_id"]) for r in links} == {
        ("cottagecore", "1"), ("cottagecore", "2"), ("goblincore", "11"), ("goblincore", "12")}
    paths = [urllib.parse.urlparse(u).path for u, _ in api.calls]
    assert sum("/contents" in p for p in paths) == 4 * 2
    assert sum("/blocks/" in p for p in paths) == 4 * 3
    assert c.requests == len(api.calls) <= c.max_requests == 4 * (2 + 3)
    placements = list(csv.DictReader(open(dirs / "placements.csv")))
    assert len(placements) == 4 * 200
    others = list(csv.DictReader(open(dirs / "block_channels.csv")))
    assert {r["channel_id"] for r in others} == {"1", "99"}   # private channel dropped

    out = "".join(open(dirs / f).read() for f in os.listdir(dirs) if f.endswith((".csv", ".json")))
    assert "Real Name" not in out and "real-user" not in out and "98765" not in out and "98766" not in out
    assert all(r["connected_by"].startswith("u_") for r in placements)

    api = FakeAPI()
    c = client(api)
    collect.collect(c, KEY)
    assert api.calls == [] and c.requests == 0
