# Music layer of the Aesthetics-KG

Songs and artists from the Aesthetics Wiki's music sections, identified in
MusicBrainz, checked for AcousticBrainz descriptors, and added to the KG (step 7 of
`graph/clean_kg.py`). Everything runs locally: MusicBrainz from its downloaded canonical
data dump, the wiki and AcousticBrainz through their public APIs (read only).

## Why

The published KG had 527 songs as bare titles, with no artist. A title such as
"1990" cannot be identified, matched to audio descriptors, or split by artist for
the experiments. The wiki itself lists far more: songs as "Title" by Artist,
artist lists, and links to YouTube and Spotify.

## Steps

| Step | Script | Output (`data/music/`) |
|---|---|---|
| 1. Fetch the wikitext of every aesthetic page in the KG (its `vibe:URL`), 50 pages per request | `extract_wiki.py fetch` | `wikitext/` (cache) |
| 2. Parse the music sections | `extract_wiki.py parse` | `songs_raw.csv`, `artists_raw.csv`, `links_raw.csv` |
| 3. Identify songs in MusicBrainz (canonical dump, `mb_dump.py`); count AcousticBrainz submissions; apply the checks (hand, then model) | `match_musicbrainz.py` | `songs.csv`, `songs_to_check.csv`, `song_review.csv`, `match_summary.json`, `mb_dump_index.pkl`, `ab_cache/` |
| 3a. Hand decisions from the spreadsheet | `review_lists.py decisions` (system Python) | `song_decisions.csv` |
| 3b. A language model on the songs the hand check left empty | `llm_check.py` (OpenAI key from the Keychain) | `llm_decisions.csv`, `llm_run.json`, `llm_cache/` |
| 4. Check the artist lists in MusicBrainz (same dump) | `match_musicbrainz.py artists` | `artists.csv`, `artist_review.csv` |
| 5. Collect everything to check by hand | `review_lists.py` (system Python) | `songs_to_check.xlsx`, `music_review.xlsx` (optional) |
| 6. Add songs and artists to the KG | `graph/clean_kg.py`, step 7 | `data/kg/aesthetics-kg.clean.ttl` |
| 7. Why the removed old KG songs are gone | `old_kg_songs.py` | `old_kg_songs_removed.csv` |
| 8. Download the AcousticBrainz descriptors (high-level of 10 submissions per recording, low-level of one) | `fetch_acousticbrainz.py` | `acousticbrainz/high-level/`, `acousticbrainz/low-level/`, `ab_submissions.csv` |
| 9. One feature table; how stable each high-level classifier is | `build_ab_features.py` | `ab_features.csv`, `ab_highlevel_stability.csv` |
| – Cross-check dump against the search web service | `compare_api_dump.py` | `api_vs_dump.csv` |

Rates: the wiki 1 request/s; AcousticBrainz at most 10 requests/s (its limit is 100
per 10 s). Every answer is cached, so a rerun fetches nothing twice. MusicBrainz is
not queried online any more (see below); `--api` still runs the old web-service
lookups (one request per 1.3 s, cached in `mb_cache/`).

The dump: `data/music/mb_canonical/musicbrainz-canonical-dump-20261103-080003/`, from
https://data.metabrainz.org/pub/musicbrainz/canonical_data/ (2.4 GB compressed, SHA-256
checked, CC0). Unpack it there with
`zstd -dc musicbrainz-canonical-dump-20261103-080003.tar.zst | tar -x --exclude '*release_redirect*'`.

### 1–2. Wiki

A section counts as music when its heading names music, songs, tracks, albums,
playlists, artists, bands, musicians, singers, DJs, producers or soundtracks
("visual artists", "album art", "logo", "musicals" do not). Each list item becomes:

- a **song**, with title and artist: `"Title" by Artist`, `Artist - "Title"`,
  `[youtube-link Title] by Artist`, `Title by Artist`, `"Title" (Remix, translation)
  by Artist`, and `"Title" de Artist` on Spanish pages (La Movida);
- **several songs** by one artist on one line, one song each: `"A", "B", and "C" by
  Artist`, `Artist – "A", "B"`, `Artist ("A," "B")`, `All songs by Artist ("A," "B",
  etc.)` (Waif, Horrorcore, Cutecore, Bimbocore, Spacecore; found in the hand check,
  17 November). Quotes inside a note or a name are not a list (`"Monster" by Dev (often
  mistakenly called "Call the Doctor")`, `Steve "Silk" Hurley`); a bracket inside a word
  is part of the name (`f(x)`);
- a song whose **order is unknown**, `A - B` without quotes ("ZZ Top - La Grange",
  "Hell is Around The Corner - Tricky"): MusicBrainz decides;
- in song sections also `''Title'', Artist` and `Title (Artist)` ("Hidden in the Sand
  (Tally Hall)"; not when the bracket is a year or a version: "(2011)", "(Cover)");
- a **song without artist**, `"Title"` alone;
- an **album**, when the section is about albums. Albums are kept in `songs_raw.csv`
  but excluded from the KG (decided 16 November 2026);
- **song or album**, a title in italics outside album and song sections. Most pages
  italicise albums (`''Biophilia'' - Björk`), but some italicise songs (Cherry Emoji
  Twitter: `''Boss Bitch'' by Doja Cat`; Ancient Egypt). MusicBrainz decides (step 3);
  in song sections an italic title is a song;
- an **artist**, a short plain name in an artist or music section
  ("Lemon Demon"); names that look like genres ("Metal", "Synthpop") are marked;
- nothing, for descriptions ("Acid House: This subgenre ...") and for items that only
  link a playlist (kept in `links_raw.csv`).

76 aesthetic pages of the KG no longer exist on the wiki under their title
(`data/music/deleted_wiki_pages.csv`, with the wiki's log entry, date and reason):

- 75 were **deleted** between June and November 2026, almost all by the wiki's
  clean-up of pages it no longer counts as aesthetics: "Not an aesthetic" (music
  genres such as Emo Rap, Reggaetonero, SoundCloud Rap; subcultures; sports; single
  subjects such as Frogcore, Mosscore, Pearlcore), redundancy, personal aesthetics,
  and two removed at their author's request.
- 1 was **renamed** without a redirect: "2000s 'Modern Baroque'" became "2000s Modern
  Baroque" (17 May 2026, "Misspelled title"). `fetch` gets it under the new title
  (`wikitext/renamed.json`); it has no music section, nor had it in the earlier scrape.

Their music is dropped (decided 17 November 2026): the earlier scrape
(`aesthetics_dataset_enriched.csv`, from the published KG's build) still had it, but a page the wiki
removed no longer vouches for its songs. The deleted aesthetics also touch the datasets: Racing is one of the 50 Are.na
aesthetics, and 9 deleted ones have Commons images (108 images: Anarcho-Punk, Bro
Culture, Business Casual, Emo Rap, Equestrian, Flamenco, Furry, Reggae, Urban Fantasy).
Whether they stay as candidate aesthetics is an open decision.

### 3. MusicBrainz and AcousticBrainz

**Why the dump.** The first run used MusicBrainz's search web service. On 16 November
it was shedding load (HTTP 503, `x-ratelimit-who: search-shed`, for everyone) and
answered about three requests a minute: about 100 songs an hour, days for all songs
and artist names. It was stopped after about 300 songs. MusicBrainz's canonical data
dump holds the same recordings: one row per recording group (one artist credit, one
recording name) with its canonical recording and release, and a redirect table with
the group's other recordings. `mb_dump.py` reads it once (32 million rows, about 3
minutes, 2.3 GB of memory) and keeps only what the lookups need. The dump is dated 3
November 2026, so recordings added to MusicBrainz after that are missing.

Songs are grouped by normalised title and main artist (accents, case, apostrophes,
punctuation, "&"/"and" and a leading "the" ignored; non-Latin scripts kept as they
are). Each song is tried with its title and artist, both ways round for an unknown order.

A recording matches when its title equals the wiki's, ignoring remasters, edits,
album/single versions, years and "feat."/"from" credits, but not remixes, live,
acoustic or other versions the wiki did not name; and when one of its credited
artists equals the wiki's main artist. Spaces are ignored in both comparisons
("9pm" = "9 PM", "foodhouse" = "food house").

| Status | Meaning | In the KG |
|---|---|---|
| matched | at least one recording matches | yes, with `skos:exactMatch` the recording |
| loose | only a near match: the artist is contained in the credit ("The Specials & Friends"), or the title has an extra part ("Ghost Town (Live)") | yes, without the MusicBrainz link; to check |
| both orders | an unknown-order item matches both ways round | no; to check |
| ambiguous | no artist given; the title exists (the note names who recorded it) | yes if the order is known; to check |
| unmatched | nothing by this artist; the note names who else recorded the title (a typo, a cover, a classical work credited to its performers) | yes if the order is known; to check |
| merged | the same recording as another song, or the same MusicBrainz title by the same main artist (spelling variants: "Ke$ha" / "Kesha") | folded into the one with most AcousticBrainz submissions |

A song has many recordings (singles, albums, compilations, remasters), and
AcousticBrainz covers only some of them. All matching recordings and the other
recordings of their groups are checked, and the song's recording is the one with the
most AcousticBrainz submissions, then MusicBrainz's canonical recording, then its
canonical release order, then the lowest MBID. The rule does not look at the song's
aesthetics. (The web-service run used the earliest release date as second key; the
dump has no dates.) AcousticBrainz counts are what the API returns today; the
descriptors themselves are not downloaded yet.

**Titles in italics** ("song or album") are songs when the title matches a recording by
the artist and the artist has no release of that name with 4 or more tracks; a release
with 1–3 tracks is a single. Title tracks therefore stay albums (`''Pornography''` by The
Cure), and so do titles MusicBrainz does not have by that artist. Albums are dropped; every
decision is in `italic_titles.csv`.

The AcousticBrainz API was checked on 16 November 2026: `count`, bulk `count` and
bulk `high-level` answer (the high-level record holds mood, danceability,
voice/instrumental, timbre, tonal/atonal and genre classifiers, from Essentia
2.1-beta1, extractor "music 1.0").

### 4. Artist lists

Each listed name is looked up once among the names under which MusicBrainz artists
are credited alone in the dump (compared after normalisation, spaces ignored; sort
names and aliases are not in the dump). Status: *song artist* (already credited on
an identified song, no lookup), *matched* (one artist), *most recordings* (several, but
one has at least 10 times the recordings of the others together: that one, e.g. "Bonobo"
the producer), *ambiguous* (several and no such favourite, e.g. two bands with the name;
the note lists them with their number of recordings), *unmatched* (none), *genre* (looks
like a genre or is an aesthetic's name, not looked up). Matched, most-recordings,
ambiguous (without a MusicBrainz link) and song artists go into the KG; unmatched and
genre names stay out.

A list under a music heading ("Music > Artists", "Bands", "Grunge and Metal Artists")
is about music. A bare "Artists" list elsewhere (column `about_music` = unclear in
`artists_raw.csv`, the parent headings in `under`) can be either: on art pages it lists
painters, sculptors and writers ("Cubism: Famous Artists", "Young Poland: Literary
Artists", "Wuxia: Martial Artists"; Emo's and Scene's "Artists" are DeviantArt
illustrators), on others musicians (Western: Bob Dylan, Dolly Parton; Nerdcore;
Tweencore). Such a list is kept when at least 75% of its names are MusicBrainz artists,
and dropped otherwise (status *not music*). On 17 November the 49 such lists on live
pages split cleanly: the 7 musicians' lists (Afrofuturism, Chaotic Academia, Farmer's
Daughter, French Girly, Nerdcore, Tweencore, Western) had 83–100% of their names in
MusicBrainz, the 42 others at most 50% (Ouji, 1 of 2 names; otherwise at most 37%).

## In the KG

- `resource/song/{title}-by-{artist}` a `vibe:Song`, label the MusicBrainz title
  when identified, else the wiki's; `vibe:hasArtist` each credited artist;
  `skos:exactMatch <https://musicbrainz.org/recording/{id}>` when matched.
  Aesthetics link to it with `vibe:hasMember` and `vibe:hasRelatedWork`, as before.
- IRIs stay ASCII like the rest of the KG: accents folded ("Beyoncé" → `beyonce`, so
  existing agents are reused); names in other scripts, which the KG's slugs would empty
  ("Мемориал", "ひまわり画像"), get a short hash of the name (`song/e6343c6e`).
  A second MusicBrainz artist with the same name gets its own node with part of its
  MBID (`agent/boa` the singer, `agent/boa-…` the band bôa).
- The published KG's title-only song nodes (`resource/song/{title}`) are removed
  (decided 17 November 2026): the wiki's current lists replace them, and the songs it
  no longer lists go. `old_kg_songs_removed.csv` says why each is gone (removed by the
  wiki's editors, page deleted, only in prose now, or still in a music list but not as
  a song).
- Artists are `vibe:Agent` nodes under `resource/agent/{name}`; an existing agent
  with the same name is reused (e.g. Lana Del Rey keeps her Wikidata link). Each has
  `vibe:hasRole vibe:artist` and, when known, `skos:exactMatch
  <https://musicbrainz.org/artist/{id}>`.
- The artist lists add `vibe:hasMember` and a `vibe:RepresentativeAssociation`
  (`resource/assoc/music/{aesthetic}-{artist}`, dimension `vibe:musicDimension`).

The role pattern was decided on 16 November: an artist is an agent with
the `vibe:ArtistRole` `vibe:artist`. The ontology had the class but no instance and no
"has role" property; `vibe:hasRole` (under `dul:hasRole`), `vibe:artist` and
`vibe:hasArtist` are in `graph/vibe_music_terms.draft.ttl`, for review.

## Manual check

`data/music/songs_to_check.xlsx` is the one to fill in: the near matches, the songs
listed without an artist (with who recorded the title) and the both-orders item.
`data/music/music_review.xlsx` is optional, for the graph's completeness only (none of
its songs has AcousticBrainz data): songs not found, merged duplicates, artists to
check. Fill only the yellow columns; reruns keep them.

How the decisions are applied (`match_musicbrainz.py`, step 5 of its docstring):

| Decision | Effect |
|---|---|
| right | the near (or first-reading) recording is the song: matched |
| wrong | it is not: the song stays, without a recording (unmatched) |
| not a song | dropped (albums, artists, descriptions) |
| an artist | the title is looked up again with that artist |
| right, where the model gave an artist | that artist (as if typed in) |
| a note alone | the song stays as the wiki gives it; the model's answer is not used |

The rows left empty by hand go to a language model (`llm_check.py`: `gpt-6-luna`,
reasoning effort low, OpenAI Responses API with structured output, 10 songs per
request). For each song it gets the wiki line, the other lines of its section, the
aesthetics, and what MusicBrainz has: the near recordings and the other credits with
the title, or for a title without artist the credits that recorded it (most recordings
first, up to 15). The hand decisions go with every request as examples of the
criteria. It answers right / wrong / not a song / an artist / unsure, with a confidence
(high, medium, low) and a reason. Only high-confidence answers are applied, and a
model's artist only when MusicBrainz has the title by that artist; a hand decision
always wins. The spreadsheet shows the model's answer next to the yellow columns, and
"now" the result; the rows nobody decided are marked "to do" and come first.

After filling in the spreadsheet: `python3 review_lists.py decisions`, then
`match_musicbrainz.py` (and `llm_check.py` for rows still empty, then
`match_musicbrainz.py` again), `match_musicbrainz.py artists`, `python3 review_lists.py`,
`graph/clean_kg.py`, `old_kg_songs.py`.

Decided without a manual check (17 November 2026): bare "Artists" lists (the 75% rule),
italic titles (MusicBrainz), shared artist names with a clear favourite (most
recordings), old KG songs the wiki no longer lists (removed), deleted pages (music
dropped).

## Results (17 November 2026, after two rounds of hand check and the model's pass)

Songs (`match_summary.json`): 6,893 rows (6,336 songs and 557 italic titles) → 3,795
songs; 309 italic titles decided by MusicBrainz, 33 songs and 276 albums (dropped);
14 dropped as not a song in the checks, 69 merged → 3,436 songs.

| Status | Songs |
|---|---|
| matched | 2,644 |
| near match, left as it is by hand | 1 |
| no artist (left so by hand: not enough context) | 83 |
| unmatched (optional check; near matches judged wrong among them) | 708 |
| merged into another song | 69 |
| not a song (dropped in the checks) | 14 |

**Checks** (`songs_to_check.xlsx`): 270 songs (138 near matches, 131 without artist,
1 both orders). The model went first over the rows the first hand round left empty
(`llm_decisions.csv`; 26 requests, about 213,000 tokens, `llm_run.json`, plus two 10-song
test runs); the second hand round then went over every row, the model's included.
266 decided by hand: near matches 104 right, 18 wrong, 12 not a song (albums such as
"White Pony", "Meteora", "Gorillaz", "Caetano Veloso"), 1 left as it is; titles without
artist 47 with the model's artist confirmed (e.g. "Santa Baby" → Eartha Kitt, Lana Del
Rey's titles on Dollette), 83 left without artist (generic titles, carols, and two where
the model's artist was not sure enough), 1 not a song. 4 by the model alone (high
confidence, not overruled). None left to do. The hand check also found the
lines with several titles, and the model's answers the `"Title" de Artist`, `By` and
`"Title" (Remix) by Artist` lines; the parser now reads them.

**AcousticBrainz: 1,964 matched songs have descriptors** (74% of the matched). The rest
are mostly too recent: AcousticBrainz stopped collecting in 2022. They cover 223
aesthetics: 149 with at least 5 songs, 75 with at least 10, 25 with at least 20 (most:
Rave 117, Funk 50, Groovival 47, Recession Pop 43, Y2K Futurism 43). 1,317 distinct main
artists, which matters for the artist-grouped splits.

**Descriptors downloaded** (17 November 2026, `fetch_acousticbrainz.py`; 275 MB raw, kept as
the API gives them). The recordings have 121,650 submissions (median 22); per recording 10
are read, drawn at random with a fixed seed (all when 10 or fewer): 14,917 high-level
documents. One submission is chosen for the low-level: files whose length is more than 10%
off the median are left out (362 recordings had some), then Essentia 2.1-beta2 (the usual
version; 2.1-beta1 and later builds lay out or compute some numbers differently), then
lossless, then the highest bit rate, then the first submitted. Result: 1,952 of the chosen
files from 2.1-beta2, 1,384 lossless (FLAC, ALAC, WAV). The high-level features are the
median over the read submissions of the same track: one file can be off ("Toxic", first
submission: not danceable, probability 1; median of 10: danceable 0.99). The median is kept
as the high-level input (decided 20 November); the stability measures are reported apart.

`ab_features.csv`: 1,956 songs × 2,008 features (35 high-level probabilities from 13
classifiers, 1,973 low-level numbers), all numbers, no gaps. The scale of the key and of the
chords is 1 for major, 0 for minor; their root note (A, C# ...) is left out, since a song
moved to another key keeps its aesthetic (20 November). 8 songs are left out: AcousticBrainz computed no high-level
for them, and their files come from newer Essentia builds (2.1-beta5, 2.1-beta6-dev)
whose low-level layout differs.

High-level classifiers (`ab_highlevel_stability.csv`): all are stable across the files of
a song (agreement 0.91–0.98), but some give nearly every song the same answer:
genre_tzanetakis "jazz" 95%, genre_dortmund "electronic" 91%; tonal_atonal calls 62% of
these songs atonal, ismir04_rhythm sorts them into ballroom dances (ChaChaCha 51%), and
genre_electronic applies five electronic genres to every song. These five are left out of
the table (decided 17 November); the 13 kept: danceability, the 7 moods, moods_mirex,
genre_rosamerica, voice/instrumental, gender, timbre.

Artist lists: 11,154 rows, 5,376 names: 1,006 song artists, 2,323 matched, 245 by most
recordings, 504 ambiguous, 1,202 unmatched, 96 genre names; 612 rows in 42 bare
"Artists" lists dropped as not musicians.

KG (`data/kg/aesthetics-kg.clean.2026-11-17.ttl`, 234,775 triples, from 150,177; the
earlier versions of the day are replaced): 3,254 songs added (2,644 with a
MusicBrainz recording), 388 old title-only songs replaced by the wiki's current entries
and 137 removed as no longer listed (`old_kg_songs_removed.csv`: 85 removed from their
page by the wiki's editors, 46 of them from Industrial, whose song list became a history;
34 on deleted pages; 11 still on the page but not as a song line, e.g. inside a paragraph
or retitled; 5 only in prose; 4 not found); 4,911 artist agents added, 5,279 agents with
the artist role, 5,698 music associations; 180 songs whose order is still unknown ("A -
B" not found either way) and 1,876 listed artists (unmatched, genre, not music) not
added. The 16 November copy is kept for comparison.

**Cross-check** (`api_vs_dump.csv`, 16 November): of the 386 songs the web service had answered
before the switch, 368 (95%) get the same status from the dump. 18 the web service
missed are found (spaces in names, all recordings instead of the first 50 search
results); 3 it found are not in the dump (e.g. "Leni" by Crystal Castles: recordings
newer than 3 November or only on unofficial releases). Of the 238 matched both ways,
the web service's recording is among the dump's in 237, and the dump finds
AcousticBrainz data for more songs (188 against 159), because it sees every recording
of a song.

## Sound concepts for S0 (agreed 20 November 2026)

S0 matches a song's descriptors to graph concepts that aesthetics link to. The ontology had
none, so `graph/vibe_sound_terms.draft.ttl` adds `vibe:MusicGenre` and `vibe:SoundQuality`
(both `dul:Concept`), the dimensions `vibe:genreDimension` and `vibe:soundDimension`, and
`vibe:associationWeight`. `sound_mapping.csv` lists the 26 concepts and the feature each one
maps to (`skos:notation`):

- 7 genres, the genre_rosamerica classes without "speech";
- 19 sound qualities: the 7 moods, danceable, vocal / instrumental, female / male voice,
  bright / dark timbre, major / minor key (`tonal.key_scale`), slow / moderate / fast tempo
  (`rhythm.bpm` below 100, 100 to 130, above 130: 376, 904 and 676 songs; AcousticBrainz
  often doubles a slow tempo, so few songs come out slow with lower bands).

Only the positive class maps ("not sad" maps to nothing); moods_mirex stays out of S0 (noisy,
overlaps with the moods) and stays a projection input.

Aesthetics will link to the concepts in two ways, each association saying where it comes from
(`prov:wasDerivedFrom`):

- from the wiki (`llm_sound.py` -> `wiki_sound_links.csv`): gpt-6-luna reads the definition and
  the music sections of the 914 pages titled as their aesthetic and lists the concepts the text
  gives the aesthetic's music, each with a verbatim quote; a link counts only when its quote is
  found in the text. `graph/clean_kg.py` step 9 adds the concept nodes and these links to the KG,
  for every aesthetic, also those without training songs. A sample is to be checked by hand.
- from the training songs (`splits/sound_links.py` -> `data/splits/train_sound_links.csv`): an
  aesthetic with at least 5 training songs is linked to a concept when its songs' average exceeds
  the average of all training songs by 0.10 or more; the gap is `vibe:associationWeight`, the
  average is kept next to it. 652 links for 101 aesthetics (Nu Metal: rock +0.53, aggressive
  +0.51 ...). Only in the experimental graph (`splits/experimental_graph.py`).

## Not done yet

- Albums (in `songs_raw.csv`) are excluded; playlists (in `links_raw.csv`) are not added.
- The splits by artist (plan, section 2) can start: the manual check is done.
- The hand check of a sample of the wiki sound links (above).
