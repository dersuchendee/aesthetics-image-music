"""Tests for the pipeline's metrics and scoring rules (pipeline/), on small hand-computed examples."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))

from colours import srgb_to_lab  # noqa: E402
from common import first_ranks, unit, zscore  # noqa: E402
from evaluate import item_metrics, ranks  # noqa: E402
from music_graph import s0_scores  # noqa: E402
from retrieval import benchmark  # noqa: E402
from text_embeddings import remove_mentions  # noqa: E402


def test_ranks_break_ties_by_candidate_order():
    order, rank = ranks(np.array([0.5, 0.9, 0.5, 0.1]))
    assert list(order) == [1, 0, 2, 3]
    assert list(rank) == [2, 1, 3, 4]
    assert list(first_ranks(np.array([[0.5, 0.9, 0.5, 0.1]]), [np.array([2])])) == [3]


def test_item_metrics_by_hand():
    # candidates 0..11; scores make the ranking 0, 1, 2, ..., 11
    scores = np.linspace(1, 0, 12)
    m = item_metrics(scores, np.array([2, 11]), {})
    assert m["hits@1"] == 0 and m["hits@5"] == 1 and m["hits@10"] == 1
    assert m["mrr"] == pytest.approx(1 / 3)
    assert m["recall@5"] == pytest.approx(0.5) and m["recall@10"] == pytest.approx(0.5)


def test_subgenre_aware_metrics():
    scores = np.linspace(1, 0, 12)
    # label 5; candidate 0 is its parent: half credit at rank 1
    m = item_metrics(scores, np.array([5]), {5: {0}, 0: {5}})
    assert m["mrr"] == pytest.approx(1 / 6) and m["mrr_sub"] == pytest.approx(1.0)
    disc = 1 / np.log2(np.arange(2, 12))
    assert m["ndcg@10_sub"] == pytest.approx((0.5 * disc[0] + 1 * disc[5]) / (1 * disc[0] + 0.5 * disc[1]))


def test_s0_weighted_mean_and_unlinked_last():
    V = np.array([[0.2, -0.1]])                    # one song, two concepts (centred values)
    W = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])  # aesthetic 2 has no link
    S = s0_scores(V, W)
    assert S[0, 0] == pytest.approx(0.2) and S[0, 1] == pytest.approx(0.05)
    assert S[0, 2] < S[0].min() + 1e-9 and np.argmin(S[0]) == 2


def test_retrieval_benchmark():
    q = [{"labels": ["goth"]}, {"labels": ["kawaii"]}]
    c = [{"labels": ["goth"]}, {"labels": ["punk"]}, {"labels": ["goth", "punk"]}]
    Q = unit(np.array([[1.0, 0.0], [0.0, 1.0]]))
    C = unit(np.array([[0.0, 1.0], [1.0, 0.0], [0.9, 0.1]]))   # for query 0: candidate 1, 2, 0
    res, top = benchmark(Q, C, q, c)
    assert res["queries_without_relevant"] == 1          # nobody else is kawaii
    assert res["recall@10"] == pytest.approx(1.0)
    disc = 1 / np.log2(np.arange(2, 5))
    assert res["ndcg@10"] == pytest.approx((disc[1] + disc[2]) / (disc[0] + disc[1]))
    assert list(top[0]) == [1, 2, 0]


def test_lab_reference_values():
    lab = srgb_to_lab([[255, 255, 255], [0, 0, 0], [255, 0, 0]])
    assert lab[0] == pytest.approx([100, 0, 0], abs=0.05)
    assert lab[1] == pytest.approx([0, 0, 0], abs=0.05)
    assert lab[2] == pytest.approx([53.24, 80.09, 67.20], abs=0.1)


def test_remove_mentions_whole_words_only():
    text, removed = remove_mentions("Inspired by Grimes and grimes, not Grimesy.", ["Grimes"], [])
    assert removed == ["Grimes"]
    assert text == "Inspired by and grimes, not Grimesy."


def test_song_titles_only_in_quotes():
    text, removed = remove_mentions('Black clothes, as in "Black" by Pearl Jam.', [], ["Black"])
    assert removed == ["Black"]
    assert text == "Black clothes, as in by Pearl Jam."


def test_dictionary_words_are_not_artist_names():
    from text_embeddings import is_english_word
    assert is_english_word("Heart") and is_english_word("Rome") and is_english_word("Friends")
    assert not is_english_word("Sewerslvt")


def test_zscore_constant_row():
    assert np.all(zscore(np.array([[3.0, 3.0]])) == 0)


# ---- content filter, LLM baseline, re-split (9 December 2026) ----

def test_arena_cap_round_robin(monkeypatch):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits"))
    import split_images
    monkeypatch.setattr(split_images, "ARENA_PER_CHANNEL", 3)
    monkeypatch.setattr(split_images, "ARENA_CAP", 100)
    # channel A holds items 1-6, B holds 4-9: shared items count for both channels
    channels_of = {str(i): ({"A"} if i < 4 else {"A", "B"} if i < 7 else {"B"}) for i in range(1, 10)}
    kept, most = split_images.arena_cap(channels_of)
    assert most <= 3
    for c in "AB":
        assert sum(c in channels_of[i] for i in kept) <= 3
    monkeypatch.setattr(split_images, "ARENA_CAP", 2)
    assert len(split_images.arena_cap(channels_of)[0]) == 2


def test_llm_name_matching_and_scores():
    from llm_baseline import TOP_K, fold, match, scores_from
    assert fold("Dark Academia aesthetic") == fold("dark-academia") == "darkacademia"
    assert fold("Café Racer") == "caferacer"
    names = ["Goth", "Dark Academia", "Vaporwave", "Cottagecore"]
    got, bad = match(["vaporwave", "Goth", "Not an aesthetic", "goth"], names)
    assert got == [2, 0] and bad == ["Not an aesthetic", "goth"]
    s = scores_from(got, [5, 0, 9, 1])
    assert s[2] == TOP_K and s[0] == TOP_K - 1
    assert list(np.argsort(-s, kind="stable")) == [2, 0, 3, 1]  # then training frequency
    assert s[1] < 1 and s[3] < 1


def test_llm_answers_both_backends():
    from common import candidates
    from llm_baseline import answer
    names = [c.replace("-", " ") for c in candidates()]
    text = json.dumps({"ranking": [names[3], "nonsense", names[0]], "explanation": "dark colours"})
    gem = {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": text}]},
                           "finishReason": "STOP"}],
           "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 100, "thoughtsTokenCount": 100}}
    e = answer("gemini", gem, names)
    assert e["status"] == "ok" and e["matched"] == [candidates()[3], candidates()[0]] and e["unmatched"] == ["nonsense"]
    assert e["dollars"] == pytest.approx((1000 * 3 + 200 * 15) / 1e6)
    assert answer("gemini", {"promptFeedback": {"blockReason": "SAFETY"}}, names)["status"] == "blocked"
    e = answer("gemma-local", {"message": {"content": text}, "prompt_eval_count": 900, "eval_count": 80,
                               "done_reason": "stop"}, names)
    assert e["status"] == "ok" and e["dollars"] == 0
    assert answer("gemma-local", {"message": {"content": "not json"}}, names)["status"] == "unparsed"
    fenced = {"candidates": [{"content": {"parts": [{"text": "```json\n" + text + "\n```"}]}, "finishReason": "STOP"}]}
    e = answer("gemma", fenced, names)
    assert e["status"] == "ok" and e["dollars"] == 0 and len(e["matched"]) == 2


def test_content_flags():
    from content_filter import CHILD, CHILD_COMMONS, flag_reasons, hits
    clean = {"clip_sexual": 0.1, "clip_fetish": 0.5, "clip_child": 0.1, "nsfw": 0.01, "child": 0.2}
    assert flag_reasons([], clean) == []
    assert flag_reasons([], {**clean, "clip_fetish": 0.95, "child": 0.45}) == ["clip fetish 0.95", "child 0.45"]
    assert flag_reasons(["nude"], {}) == ["text: nude", "no scores"]
    assert hits(CHILD_COMMONS, "Category:Girls in dresses") == ["girls"] and hits(CHILD, "e-girls moodboard") == []


def test_hand_check_drops(tmp_path, monkeypatch):
    import resplit
    path = tmp_path / "commons_hand_check.csv"
    path.write_text("kind,aesthetic,image_id,decision,note\nimage,goth,a1,no,\nimage,goth,a2,unsure,\n"
                    "aesthetic,lumberjack,,label wrong; done,\naesthetic,emo,,done,\n", encoding="utf-8")
    monkeypatch.setattr(resplit, "HAND_CHECK", str(path))
    labels, pairs, images, source = resplit.pool_drops()
    assert labels == {resplit.R + "lumberjack"} and not images and source == str(path)
    assert pairs == {("a1", resplit.R + "goth"), ("a2", resplit.R + "goth")}
    monkeypatch.setattr(resplit, "UNSURE_DROPS", False)
    assert resplit.pool_drops()[1] == {("a1", resplit.R + "goth")}


def test_ablation_rank_matches_evaluation_ties():
    from quality_check import ablate, rank_of
    row = np.array([0.5, 0.9, 0.5, 0.1])
    assert [rank_of(row, j) for j in range(4)] == list(ranks(row)[1])
    rows = []
    base = np.array([1.0, 0.8, 0.2])
    ablate(rows, "M1", "img", 0, "a", ["f1", "f2"], {"f3"}, lambda drop: base - 0.5 * len(drop) * np.eye(3)[0],
           rng=__import__("random").Random(0))
    assert [(r[3], r[5], r[6]) for r in rows] == [("first cited", 1, 2), ("all cited", 1, 3), ("one not cited", 1, 2)]


def test_krippendorff_ordinal():
    from human_eval import krippendorff_ordinal
    assert krippendorff_ordinal({"a": [1, 1], "b": [3, 3], "c": [5, 5]}) == pytest.approx(1.0)
    close = krippendorff_ordinal({"a": [1, 2], "b": [3, 3], "c": [5, 4], "d": [2, 1]})
    far = krippendorff_ordinal({"a": [1, 5], "b": [5, 1], "c": [3, 1], "d": [1, 3]})
    assert 0 < close < 1 and far < close
