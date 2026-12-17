"""Collect Are.na channels about Wiki aesthetics, within the scale agreed with Are.na.

Are.na (help@are.na, 2026-11-02) allows collection through the public API "at a
reasonable scale ... and rate" with a recognizable user-agent; on 2026-11-04 it approved
the scale below, closed channels, and downloading images once at 400 px for embeddings
(ACCESS_AND_LICENSING.md §5). The caps below are
the ones stated in our reply (ACCESS_AND_LICENSING.md §4); each stage computes its
maximum number of requests up front and stops if it would go over.

Stages (resumable: every response is cached, so nothing is fetched twice):
  discover  one channel search per KG aesthetic (Premium endpoint). A channel
            matches an aesthetic when its title contains the aesthetic's label or
            an alternative label, anyone can view it (public or closed), and it holds
            >= MIN_BLOCKS blocks.
  select    offline. The PER_STRATUM aesthetics with the most channels named after them
            (title = label plus filler words such as "aesthetic" or "moodboard"; "Industrial
            Goods" contains "industrial" but is not named after it)
            among those with >= MIN_POOL_IMAGES licensed Commons images (so the
            visual, graph and Are.na views can be compared), and PER_STRATUM
            among the rest.
  collect   for each selected aesthetic, its first CHANNELS_PER_AESTHETIC matching
            channels: up to CONTENTS_PAGES x 100 connections each (block,
            connected_by, connected_at, source URL, original image URL), and for
            up to BLOCKS_PER_CHANNEL image blocks per channel, the other channels
            the block is in.

Rate: one request every MIN_INTERVAL seconds, single-threaded. A 429 ends the run.
No image files are downloaded.

Personal data: raw responses (with usernames) stay in data/arena/raw on this
machine. Output tables carry keyed pseudonyms of user and group ids (HMAC-SHA256;
the key is in the macOS Keychain, see setup_keychain.sh).

Usage (run.sh passes the token and pseudonym key from the Keychain):
  ./run.sh discover|select|collect [--dry-run] [--max-requests N]
"""
import argparse
import csv
import hashlib
import hmac
import json
import os
import random
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data", "arena")
RAW = os.path.join(DATA, "raw")
TTL = os.path.join(ROOT, "data", "kg", "aesthetics-kg.clean.ttl")
ENTITIES = os.path.join(ROOT, "graph", "embeddings", "entities.json")
PER_ITEM = os.path.join(ROOT, "linking", "results", "per_item.csv")
CONTACT_FILE = os.path.join(HERE, "contact.txt")
API = "https://api.are.na/v3"
UA = "aesthetics-kg-research/0.1 (https://github.com/<repository>"
MIN_INTERVAL = 3.0
MIN_BLOCKS = 10
MIN_CHANNELS = 3
MIN_POOL_IMAGES = 5
PER_STRATUM = 25
CHANNELS_PER_AESTHETIC = 10
CONTENTS_PAGES = 3
BLOCKS_PER_CHANNEL = 20
SEED = "arena-pilot-2026-11"
VISIBLE = {"public", "closed"}   # closed: anyone can view, only collaborators add
# Selection design choices (2026-11-04, ACCESS_AND_LICENSING.md §6). Labels that are also everyday
# words are left out, since a channel named "Metal" or "Swag" may be about something else; the next
# aesthetic in the ranking takes the slot. Cottagecore is added by hand (the TikTok study's aesthetic).
EXCLUDED = {"swag", "scene", "metal", "peeps", "corporate", "mod"}
INCLUDED = {"cottagecore"}
FILLER = {"a", "the", "my", "s", "aesthetic", "aesthetics", "core", "style", "vibe", "vibes", "mood", "moodboard",
          "board", "inspo", "inspiration", "ref", "refs", "reference", "references", "archive", "collection",
          "art", "visual", "visuals", "imagery", "images", "pics", "stuff", "things", "misc"}


class Stop(Exception):
    """Ends the run; everything fetched so far stays cached."""


def urllib_transport(url, headers, timeout=60):
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers or {}), e.read().decode("utf-8", "replace")[:500]
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        return 0, {}, repr(e)


class Client:
    """Cached, rate-limited GET with a hard request budget. The token is never part of the cache."""

    def __init__(self, token=None, contact=None, max_requests=0, offline=False,
                 transport=urllib_transport, sleep=time.sleep, clock=time.monotonic):
        self.cache = RAW
        self.headers = {"User-Agent": UA + (f"; {contact})" if contact else ")"),
                        "Accept": "application/json"}
        if token:
            self.headers["Authorization"] = f"Bearer {token}"
        self.max_requests, self.offline = max_requests, offline
        self.transport, self.sleep, self.clock = transport, sleep, clock
        self.requests, self._last, self._start = 0, None, clock()

    def _path(self, url):
        return os.path.join(self.cache, hashlib.sha1(url.encode()).hexdigest() + ".json")

    def is_cached(self, path, **params):
        return os.path.exists(self._path(self.url(path, **params)))

    @staticmethod
    def url(path, **params):
        query = urllib.parse.urlencode(sorted((k, v) for k, v in params.items() if v is not None))
        return API + path + (f"?{query}" if query else "")

    def get(self, path, **params):
        """Response body, or None for a missing or inaccessible resource (also cached)."""
        url = self.url(path, **params)
        cached = self._path(url)
        if os.path.exists(cached):
            return json.load(open(cached))["body"]
        if self.offline:
            raise Stop(f"not cached: {url}")
        for attempt in range(3):
            if self.requests >= self.max_requests:
                raise Stop(f"request budget of {self.max_requests} reached")
            if self._last is not None:
                wait = self._last + MIN_INTERVAL - self.clock()
                if wait > 0:
                    self.sleep(wait)
            self._last = self.clock()
            self.requests += 1
            if self.requests % 50 == 0:
                print(f"  {self.requests}/{self.max_requests} requests, "
                      f"{(self.clock() - self._start) / 60:.0f} min", flush=True)
            status, headers, body = self.transport(url, self.headers)
            self.rate_limit = {k: v for k, v in headers.items() if k.lower().startswith("x-ratelimit")}
            if status == 429:
                raise Stop(f"rate limited (429, Retry-After {headers.get('Retry-After')}); rerun later")
            if status == 401 or status == 400 or (status == 403 and path == "/search"):
                raise Stop(f"HTTP {status} on {url}: {body}")
            if status in (200, 403, 404, 410):
                self._save(cached, url, status, body if status == 200 else None)
                return body if status == 200 else None
            print(f"  retry {attempt + 1} after HTTP {status}: {str(body)[:200]}", file=sys.stderr, flush=True)
            self.sleep(30 * (attempt + 1))
        raise Stop(f"giving up on {url}")

    def _save(self, cached, url, status, body):
        os.makedirs(self.cache, exist_ok=True)
        entry = {"url": url, "status": status,
                 "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "rate_limit": getattr(self, "rate_limit", {}), "body": body}
        with open(cached + ".tmp", "w") as f:
            json.dump(entry, f)
        os.replace(cached + ".tmp", cached)


def tokens(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z0-9]+", text)


def label_span(words, label):
    """(i, j) when title words i..j, joined, equal the label's words joined; else None."""
    want = "".join(tokens(label))
    if not want:
        return None
    for i in range(len(words)):
        run = ""
        for j in range(i, len(words)):
            run += words[j]
            if run == want:
                return i, j
            if not want.startswith(run):
                break
    return None


def title_match(title, labels):
    """The first label whose words, joined, equal consecutive title words joined.

    'Cottagecore' matches 'cottage core moodboard' and '#cottagecore';
    'Emo' does not match 'memories'.
    """
    words = tokens(title)
    return next((label for label in labels if label_span(words, label)), None)


def named_after(title, label):
    """True when the title is the label plus at most filler words and numbers.

    'Cottage Core moodboard', 'Y2K Aesthetic' and "CHRISTMAS '23" are named after their
    aesthetic; 'Industrial Goods' and 'Alternative Education' only contain the word.
    """
    words = tokens(title)
    span = label_span(words, label)
    return bool(span) and all(w in FILLER or w.isdigit() for w in words[:span[0]] + words[span[1] + 1:])


def search_params(label):
    return {"query": label, "type": "Channel", "per": 100, "page": 1}


def matching_channels(body, labels):
    """(search rank, channel, matched label) for viewable channels whose title names the aesthetic.

    Channels named after the aesthetic come first, then by search rank.
    """
    out = []
    for rank, ch in enumerate((body or {}).get("data", []), 1):
        if ch.get("type") != "Channel" or ch.get("visibility") not in VISIBLE or ch.get("state") != "available":
            continue
        if (ch.get("counts") or {}).get("blocks", 0) < MIN_BLOCKS:
            continue
        label = title_match(ch.get("title") or "", labels)
        if label:
            out.append((rank, ch, label))
    out.sort(key=lambda m: (not named_after(m[1].get("title") or "", m[2]), m[0]))
    return out


def pseudo(key, entity):
    if not entity or entity.get("id") is None:
        return ""
    kind = entity.get("type") or "User"
    digest = hmac.new(key, f"{kind}:{entity['id']}".encode(), hashlib.sha256).hexdigest()[:16]
    return f"{kind[0].lower()}_{digest}"


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def load_aesthetics():
    from rdflib import Graph, Literal, URIRef
    from rdflib.namespace import RDFS, SKOS

    def first(s, p):
        vals = sorted((o for o in g.objects(s, p) if isinstance(o, Literal)),
                      key=lambda o: (o.language not in ("en", None), str(o)))
        return str(vals[0]) if vals else None

    g = Graph()
    g.parse(TTL, format="turtle")
    pool = Counter(slug for r in csv.DictReader(open(PER_ITEM)) for slug in r["labels"].split("|"))
    out = []
    for e in json.load(open(ENTITIES)):
        s, slug = URIRef(e), e.rsplit("/", 1)[-1]
        label = first(s, SKOS.prefLabel) or first(s, RDFS.label) or slug
        alts = sorted({str(o) for o in g.objects(s, SKOS.altLabel)} - {label})
        out.append({"slug": slug, "label": label, "alt_labels": alts, "pool_images": pool.get(slug, 0)})
    return out


def discover(client, aesthetics, dry_run=False, max_requests=None):
    todo = [a for a in aesthetics if not client.is_cached("/search", **search_params(a["label"]))]
    client.max_requests = min(len(todo), max_requests or len(todo))
    print(f"discover: {len(aesthetics)} aesthetics, {len(todo)} searches not cached; "
          f"at most {client.max_requests} requests, about {client.max_requests * MIN_INTERVAL / 60:.0f} min")
    if dry_run:
        return
    rows = []
    for n, a in enumerate(aesthetics, 1):
        body = client.get("/search", **search_params(a["label"]))
        found = matching_channels(body, [a["label"]] + a["alt_labels"])
        named = [ch for _, ch, label in found if named_after(ch.get("title") or "", label)]
        rows.append({"slug": a["slug"], "label": a["label"], "alt_labels": json.dumps(a["alt_labels"]),
                     "pool_images": a["pool_images"],
                     "stratum": "commons" if a["pool_images"] >= MIN_POOL_IMAGES else "other",
                     "search_total": ((body or {}).get("meta") or {}).get("total_count", 0),
                     "matching_channels": len(found),
                     "matching_blocks": sum(ch["counts"]["blocks"] for _, ch, _ in found),
                     "named_channels": len(named), "named_blocks": sum(ch["counts"]["blocks"] for ch in named),
                     "example_titles": json.dumps([ch["title"] for _, ch, _ in found[:3]], ensure_ascii=False)})
        if n % 100 == 0:
            print(f"discover {n}/{len(aesthetics)}", flush=True)
    os.makedirs(DATA, exist_ok=True)
    write_csv(os.path.join(DATA, "discovery.csv"), rows)
    with_any = sum(r["matching_channels"] > 0 for r in rows)
    eligible = sum(r["named_channels"] >= MIN_CHANNELS for r in rows)
    print(f"discover: {with_any}/{len(rows)} aesthetics have at least one matching channel "
          f"(of the first 100 search results), {eligible} have >= {MIN_CHANNELS} named after them; "
          f"{client.requests} requests made")


def select():
    rows = list(csv.DictReader(open(os.path.join(DATA, "discovery.csv"))))
    for r in rows:
        for k in ("matching_channels", "matching_blocks", "named_channels", "named_blocks"):
            r[k] = int(r[k])
    order = lambda r: (-r["named_channels"], -r["named_blocks"], r["slug"])
    ok = sorted((r for r in rows if r["named_channels"] >= MIN_CHANNELS and r["slug"] not in EXCLUDED), key=order)

    def stratum(name):
        picked = [r for r in ok if r["stratum"] == name and r["slug"] in INCLUDED]
        return picked + [r for r in ok if r["stratum"] == name and r not in picked][:PER_STRATUM - len(picked)]

    chosen = stratum("commons") + stratum("other")
    chosen += [r for r in ok if r not in chosen][:2 * PER_STRATUM - len(chosen)]
    chosen_slugs = {r["slug"]: i for i, r in enumerate(sorted(chosen, key=order), 1)}
    for r in rows:
        r["selected"] = r["slug"] in chosen_slugs
        r["selection_rank"] = chosen_slugs.get(r["slug"], "")
        r["selection_note"] = ("excluded: label is also an everyday word" if r["slug"] in EXCLUDED else
                               "included by hand" if r["slug"] in INCLUDED else "")
    write_csv(os.path.join(DATA, "selection.csv"), sorted(rows, key=order))
    counts = Counter(r["stratum"] for r in chosen)
    print(f"select: {len(chosen)} aesthetics ({counts['commons']} with Commons images, {counts['other']} without)")
    for r in sorted(chosen, key=order):
        print(f"  {r['slug']:<28} {r['stratum']:<8} {r['named_channels']:>3} named channels  {r['example_titles']}")


def collect(client, key, dry_run=False, max_requests=None):
    selected = [r for r in csv.DictReader(open(os.path.join(DATA, "selection.csv"))) if r["selected"] == "True"]
    channels, channel_aesthetic = {}, []
    for r in selected:
        body = client.get("/search", **search_params(r["label"]))
        for rank, ch, label in matching_channels(body, [r["label"]] + json.loads(r["alt_labels"]))[:CHANNELS_PER_AESTHETIC]:
            channels.setdefault(ch["id"], ch)
            channel_aesthetic.append({"aesthetic": r["slug"], "channel_id": ch["id"], "search_rank": rank,
                                      "evidence": f"title {'named after' if named_after(ch['title'] or '', label) else 'contains'} '{label}'", "review": ""})
    plan = len(channels) * (CONTENTS_PAGES + BLOCKS_PER_CHANNEL)
    client.max_requests = min(plan, max_requests or plan)
    print(f"collect: {len(selected)} aesthetics, {len(channels)} channels; "
          f"at most {client.max_requests} requests, about {client.max_requests * MIN_INTERVAL / 3600:.1f} h "
          f"(cached responses are free)")
    if dry_run:
        return

    placements, block_channels, looked_up = [], [], set()
    for n, (cid, ch) in enumerate(channels.items(), 1):
        items = []
        for page in range(1, CONTENTS_PAGES + 1):
            body = client.get(f"/channels/{cid}/contents", per=100, page=page)
            if not body:
                break
            items += body.get("data", [])
            if not body["meta"].get("has_more_pages"):
                break
        for it in items:
            conn, src, img = it.get("connection") or {}, it.get("source") or {}, it.get("image") or {}
            placements.append({
                "channel_id": cid, "item_id": it.get("id"), "item_type": it.get("type"),
                "connection_id": conn.get("id"), "connected_at": conn.get("connected_at"),
                "connected_by": pseudo(key, conn.get("connected_by")),
                "position": conn.get("position"), "pinned": conn.get("pinned"),
                "creator": pseudo(key, it.get("user") or it.get("owner")), "created_at": it.get("created_at"),
                "title": it.get("title"), "source_url": src.get("url"),
                "source_provider": (src.get("provider") or {}).get("name"),
                "image_src": img.get("src"), "image_small": (img.get("small") or {}).get("src"),
                "image_filename": img.get("filename"),
                "image_content_type": img.get("content_type"), "image_width": img.get("width"),
                "image_height": img.get("height"), "image_file_size": img.get("file_size")})
        images = sorted({it["id"] for it in items if it.get("type") == "Image"})
        sample = random.Random(f"{SEED}:{cid}").sample(images, min(BLOCKS_PER_CHANNEL, len(images)))
        for bid in sorted(sample):
            if bid in looked_up:
                continue
            looked_up.add(bid)
            body = client.get(f"/blocks/{bid}/connections", per=100, page=1)
            if not body:
                continue
            for other in body.get("data", []):
                if other.get("visibility") not in VISIBLE:
                    continue
                block_channels.append({
                    "block_id": bid, "sampled_from": cid, "channel_id": other.get("id"),
                    "channel_title": other.get("title"), "channel_slug": other.get("slug"),
                    "owner": pseudo(key, other.get("owner")), "channel_blocks": (other.get("counts") or {}).get("blocks"),
                    "in_collected_set": other.get("id") in channels,
                    "block_total_channels": body["meta"].get("total_count")})
        if n % 10 == 0:
            print(f"collect: channel {n}/{len(channels)}", flush=True)

    channel_rows = [{"channel_id": cid, "slug": ch.get("slug"), "title": ch.get("title"),
                     "description": (ch.get("description") or {}).get("plain"),
                     "owner": pseudo(key, ch.get("owner")), "owner_type": (ch.get("owner") or {}).get("type"),
                     "blocks": (ch.get("counts") or {}).get("blocks"), "created_at": ch.get("created_at"),
                     "updated_at": ch.get("updated_at")} for cid, ch in channels.items()]
    write_csv(os.path.join(DATA, "channels.csv"), channel_rows)
    write_csv(os.path.join(DATA, "channel_aesthetic.csv"), channel_aesthetic)
    write_csv(os.path.join(DATA, "placements.csv"), placements)
    write_csv(os.path.join(DATA, "block_channels.csv"), block_channels)
    images = [p for p in placements if p["item_type"] == "Image"]
    summary = {
        "collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "caps": {"channels_per_aesthetic": CHANNELS_PER_AESTHETIC, "contents_pages_of_100": CONTENTS_PAGES,
                 "image_blocks_per_channel": BLOCKS_PER_CHANNEL, "min_interval_s": MIN_INTERVAL},
        "contents_sort": "API default (position_desc)",
        "aesthetics": len(selected), "channels": len(channels), "placements": len(placements),
        "image_placements": len(images), "unique_image_blocks": len({p["item_id"] for p in images}),
        "image_blocks_looked_up": len(looked_up), "other_channel_rows": len(block_channels),
        "image_placements_with_source_url": sum(bool(p["source_url"]) for p in images),
        "top_source_providers": Counter(p["source_provider"] or "(none)" for p in images).most_common(20),
        "requests_this_run": client.requests,
    }
    json.dump(summary, open(os.path.join(DATA, "collect_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("discover", "select", "collect"))
    ap.add_argument("--dry-run", action="store_true", help="print the plan; no network")
    ap.add_argument("--max-requests", type=int, help="lower the stage's request budget")
    ap.add_argument("--only", nargs="+", metavar="SLUG", help="discover: search only these aesthetics")
    args = ap.parse_args()
    try:
        if args.stage == "select":
            return select()
        contact = os.environ.get("ARENA_CONTACT") or \
            (open(CONTACT_FILE).read().strip() if os.path.exists(CONTACT_FILE) else "")
        token = os.environ.get("ARENA_TOKEN") or None
        key = os.environ.get("ARENA_PSEUDONYM_KEY", "").encode()
        if not args.dry_run:
            if not contact:
                raise Stop(f"no contact for the user-agent: write an email address to {CONTACT_FILE}")
            if not token:
                raise Stop("ARENA_TOKEN is not set: run through ./run.sh after setup_keychain.sh")
            if args.stage == "collect" and len(key) < 32:
                raise Stop("ARENA_PSEUDONYM_KEY missing or short: run setup_keychain.sh")
        client = Client(token=token, contact=contact, offline=args.dry_run)
        if args.stage == "discover":
            aesthetics = [a for a in load_aesthetics() if not args.only or a["slug"] in args.only]
            if not aesthetics:
                raise Stop(f"no aesthetic with slug {args.only}")
            discover(client, aesthetics, args.dry_run, args.max_requests)
        else:
            collect(client, key, args.dry_run, args.max_requests)
    except Stop as e:
        print(f"stopped: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
