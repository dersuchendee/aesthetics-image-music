"""Tests for the music layer (music/extract_wiki.py, music/match_musicbrainz.py), offline."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "music"))

from extract_wiki import about_music, parse_items, parse_line, sections  # noqa: E402
from fetch_acousticbrainz import choose, sample, same_track  # noqa: E402
from match_musicbrainz import apply_decision, core, judge, norm, other_version, song_or_album  # noqa: E402


@pytest.mark.parametrize("line,kind,expected", [
    ('*"The Big Black" by The Quick Brown Fox (speedcore influence).', "music",
     ("song", "The Big Black", "The Quick Brown Fox", "title-artist")),
    ('* "Middle" by DJ Snake ft. Bipolar Sunshine', "music", ("song", "Middle", "DJ Snake ft. Bipolar Sunshine",
                                                             "title-artist")),
    ('*[https://www.youtube.com/watch?v=JoXVYSV4Xcs "I Want Candy"] by Bow Wow (1982)', "music",
     ("song", "I Want Candy", "Bow Wow", "title-artist")),
    ('* [https://youtu.be/WugmQuBVwGU Facebook by Hambog ng Sagpro]', "music",
     ("song", "Facebook", "Hambog ng Sagpro", "title-artist")),
    ('* Simon & Garfunkel - "The Boxer"', "music", ("song", "The Boxer", "Simon & Garfunkel", "artist-title")),
    ('* ZZ Top - La Grange', "music", ("song", "ZZ Top", "La Grange", "unknown")),
    ("* ''Biophilia'' - Björk", "album", ("album", "Biophilia", "Björk", "unknown")),
    ("*''Boss Bitch'' by Doja Cat", "music", ("song or album", "Boss Bitch", "Doja Cat", "title-artist")),
    ("*''Boss Bitch'' by Doja Cat", "song", ("song", "Boss Bitch", "Doja Cat", "title-artist")),
    ("* ''Down Under'', Men at Work", "song", ("song", "Down Under", "Men at Work", "title-artist")),
    ("*Hidden in the Sand (Tally Hall)", "song", ("song", "Hidden in the Sand", "Tally Hall", "title-artist")),
    ("*Hidden in the Sand (2011)", "song", ("artist", "", "Hidden in the Sand", "artist")),
    ("*Willow Smith (WILLOW)", "music", ("artist", "", "Willow Smith", "artist")),
    ('*Stand by Me by Ben E. King', "song", ("song", "Stand by Me", "Ben E. King", "title-artist")),
    ('*Lemon Demon', "music", ("artist", "", "Lemon Demon", "artist")),
    ('* "Red Light" by f(x)', "music", ("song", "Red Light", "f(x)", "title-artist")),
    ('* "Bailando" de Alaska y los Pegamoides', "music", ("song", "Bailando", "Alaska y los Pegamoides", "title-artist")),
    ('*"Coconuts" By Kim Petras', "music", ("song", "Coconuts", "Kim Petras", "title-artist")),
    ('*"Aishite, Aishite, Aishite" (Love Me, Love Me, Love Me) by Kikuo', "music",
     ("song", "Aishite, Aishite, Aishite", "Kikuo", "title-artist")),
    ('*"2 Phút Hơn" (KAIZ Remix) - Pháo', "music", ("song", "2 Phút Hơn", "Pháo", "title-artist")),
    ("* “Three Lions” (1996) – The unofficial anthem of the era, tied to Euro ’96 and national optimism.", "music",
     ("song", "Three Lions", "", "title-only")),
    ('* Mephisto Walz - deathrock, gothic rock, ethereal wave', "music", ("artist", "", "Mephisto Walz", "artist")),
])
def test_parse_line(line, kind, expected):
    e = parse_line(line, kind)
    assert (e["type"], e["title"], e["artist"], e["order"]) == expected


@pytest.mark.parametrize("line,titles,artist", [
    ('* "Criminal", "Paper Bag", and "I Want You To Love Me" by Fiona Apple',
     ["Criminal", "Paper Bag", "I Want You To Love Me"], "Fiona Apple"),
    ('* "My Own Summer (Shove It)" and "Be Quiet and Drive (Far Away)" by Deftones',
     ["My Own Summer (Shove It)", "Be Quiet and Drive (Far Away)"], "Deftones"),
    ("* Insane Clown Posse – “Mental Warp”, “The Tower”, and “Under the Moon”",
     ["Mental Warp", "The Tower", "Under the Moon"], "Insane Clown Posse"),
    ("*Hatsune Miku (\"''Ievan Polkka'',\" \"''PoPiPo''\")", ["Ievan Polkka", "PoPiPo"], "Hatsune Miku"),
    ("*All songs by Lil Mariko (\"Shiny,\" \"Hi, I'm a Slut\", etc.)", ["Shiny", "Hi, I'm a Slut"], "Lil Mariko"),
    ('* Celestial-themed songs by LOONA ("Star", "Satellite", "365")', ["Star", "Satellite", "365"], "LOONA"),
])
def test_lines_with_several_titles_give_one_song_each(line, titles, artist):
    found = parse_items(line, "song")
    assert [e["title"] for e in found] == titles and {e["artist"] for e in found} == {artist}


@pytest.mark.parametrize("line", ['*"Monster" by Dev (often mistakenly called "Call the Doctor")',
                                  '*"Jack Your Body" by Steve "Silk" Hurley'])
def test_quotes_in_a_note_or_name_are_not_a_title_list(line):
    assert len(parse_items(line, "song")) == 1


def test_artist_lists_outside_music_headings_are_unclear():
    text = "==Visuals==\n==Music==\n===Notable Artists===\n*A\n==Notable Artists==\n*B\n==Bands==\n*C\n"
    found = {(h, " > ".join(p)): about_music(h, p) for h, _, p in sections(text)}
    assert found[("Notable Artists", "Music")] and found[("Bands", "")]
    assert not found[("Notable Artists", "")]   # Cubism: "Famous Artists" are painters


def test_italic_titles_are_songs_only_when_musicbrainz_has_no_album_of_that_name():
    assert song_or_album("matched", 0) == (True, "song: a recording by this artist, no release of this name")
    assert song_or_album("matched", 1)[0] and not song_or_album("matched", 9)[0]   # a single; an album's title track
    assert not song_or_album("unmatched", None)[0] and not song_or_album("matched", None)[0]


def test_parse_line_skips_descriptions():
    assert parse_line("*'''[[Acid House]]:''' This subgenre of house music emerged in Chicago", "music") is None


def test_norm_keeps_scripts_and_ignores_typography():
    assert norm("Мало") == "мало" and norm("’03 Bonnie & Clyde") == norm("'03 Bonnie and Clyde")
    assert norm("The Specials") == "specials" and core("Song (Remastered 2011)") == "song"


@pytest.mark.parametrize("recording,wanted,other", [
    ("100% of Disin’ You (Mike Dunn’s Houze mixx)", "100% of Disin' You", True),
    ("1-800 Suicide (New vocal version)", "1-800 Suicide", True),
    ("Song (Live at Wembley)", "Song", True),
    ("Song (Remastered 2011)", "Song", False),
    ("Song - 2011 Remaster", "Song", False),
    ("Song (feat. X)", "Song", False),
    ("Song (Original Mix)", "Song", False),
])
def test_other_version(recording, wanted, other):
    assert other_version(recording, wanted) is other


def recording(title, artist, rid):
    return {"id": rid, "title": title, "artist-credit": [{"name": artist, "joinphrase": "", "artist": {"name": artist}}]}


def test_judge_ignores_spaces():
    exact, _, _ = judge([recording("9 PM (Till I Come)", "ATB", "a"), recording("8 now", "food house", "b")],
                        "9pm (Till I Come)", "ATB")
    assert [r["id"] for r in exact] == ["a"]
    assert [r["id"] for r in judge([recording("8 now", "food house", "b")], "8 now", "foodhouse")[0]] == ["b"]


def credited(title, rid, *artists, credit=""):
    return {"id": rid, "title": title, "credit": credit,
            "artist-credit": [{"name": n, "joinphrase": "", "artist": {"name": n}} for n in artists]}


def test_judge_several_artists_and_short_names():
    recs = [credited("We Appreciate Power", "a", "Grimes", "HANA", credit="Grimes & HANA"),
            credited("Telegram", "b", "k.", credit="k.")]
    assert [r["id"] for r in judge(recs, "We Appreciate Power", "Grimes & HANA")[0]] == ["a"]
    exact, loose, other = judge(recs, "Telegram", "Björk")
    assert not exact and not loose and [r["id"] for r in other] == ["b"]   # "k" is not part of "bjork"


def test_judge():
    recs = [recording("Ghost Town", "The Specials", "a"), recording("Ghost Town (Live)", "The Specials", "b"),
            recording("Ghost Town", "Madonna", "c"), recording("Ghost Town", "The Specials & Friends", "d")]
    exact, loose, other = judge(recs, "Ghost Town", "The Specials")
    assert [r["id"] for r in exact] == ["a"] and [r["id"] for r in loose] == ["b", "d"]   # live: near, to check
    assert [r["id"] for r in other] == ["c"]


def test_decisions_on_songs_to_check():
    song = {"title": "Ghost Town", "artist": "The Specials", "order": "title-artist"}
    found = ("loose", "Ghost Town", "The Specials", [recording("Ghost Town (Live)", "The Specials", "b")], "near")
    assert apply_decision(song, {"decision": "right", "artist": "", "by": "hand"}, found)[0] == "matched"
    assert apply_decision(song, {"decision": "wrong", "artist": "", "by": "hand"}, found)[:4] == \
        ("unmatched", "Ghost Town", "The Specials", [])
    assert apply_decision(song, {"decision": "not a song", "artist": "", "by": "gpt-6-luna"}, found)[0] == "not a song"
    assert apply_decision(song, {"decision": "", "artist": "", "by": "hand"}, found) is None   # a note alone


def test_an_artist_given_for_a_title_is_looked_up_again():
    def search(title, artist):
        return [recording("Santa Baby", "Eartha Kitt", "e"), recording("Santa Baby", "Madonna", "m")]
    song, found = {"title": "Santa Baby", "artist": "", "order": "title-only"}, ("ambiguous", "Santa Baby", "", [], "")
    got = apply_decision(song, {"decision": "artist", "artist": "Eartha Kitt", "by": "gpt-6-luna"}, found, search)
    assert got[0] == "matched" and [r["id"] for r in got[3]] == ["e"]
    # a model's artist that MusicBrainz lacks changes nothing; a hand one is kept, without a recording
    assert apply_decision(song, {"decision": "artist", "artist": "Bing", "by": "gpt-6-luna"}, found, search) is None
    assert apply_decision(song, {"decision": "", "artist": "Bing", "by": "hand"}, found, search)[:3] == \
        ("unmatched", "Santa Baby", "Bing")


def submission(length, lossless=0, bit_rate=192000, essentia="2.1-beta2"):
    return {"metadata": {"audio_properties": {"length": length, "lossless": lossless, "bit_rate": bit_rate,
                                              "codec": "flac" if lossless else "mp3"},
                         "version": {"lowlevel": {"essentia": essentia}}}}


def test_the_submissions_read_are_a_fixed_random_sample():
    assert sample("a", 4) == [0, 1, 2, 3] and sample("a", 200) == sample("a", 200)
    assert len(sample("a", 200)) == 10 and sample("a", 200) != list(range(10))


def test_choosing_a_submission():
    docs = {"0": submission(200), "1": submission(201, bit_rate=320000), "2": submission(330, lossless=1),
            "3": submission(199, lossless=1, essentia="2.1-beta1")}
    assert sorted(same_track(docs)) == [0, 1, 3]   # 330 s: another track
    assert choose(docs)[0] == 1                    # beta2 before lossless, then the higher bit rate
    docs["4"] = submission(202, lossless=1)
    assert choose(docs)[0] == 4
    assert choose({"0": submission(200), "1": submission(400)})[0] == 0   # two files: no length check
