"""Preliminary results report -> results/preliminary_results.html: a page that pastes into Google Docs with its
tables (light colours, inline styles on every cell).

Reads results/prediction_metrics.csv, results/retrieval__seed{S}.json, results/quality_check/auto_checks.json,
results/selection_image_graph_seed{S}.json, data/music/wiki_sound_check.csv and data/pool/handcheck/withheld.csv.
The numbers of the side experiments and the pilot ratings are written below (SIDE, PILOT). Rerun after new results.

Usage: ../.venv/bin/python results_report.py
"""
import csv
import html
import json
import os
import time
from math import comb

import numpy as np

from common import DATA, RESULTS, SEEDS, candidates, items_of

OUT = os.path.join(RESULTS, "preliminary_results.html")
B = "border:1px solid #999999; padding:4px 6px;"
HEAD = B + " background:#eeeeee; text-align:left;"
GROUP = B + " background:#f6f6f6; font-weight:bold;"

# Side experiments (10 December 2026), not in the metrics file
SIDE = {"motif_links_validation": "M2 +0.010, M3 +0.008, S2 +0.007",
        "colour_links": 166, "hubness_share": "59% of the validation images were assigned to the same 4 aesthetics",
        "calibration": "on M4, held-out MRR 0.254 → 0.275 but overall −0.03; no use on M2 or M3",
        "unseen": ("M2 ranks a median of 95 trained aesthetics above the right unseen one, and puts the right one at "
                   "median rank 145 even among the 694 aesthetics without training images (CLIP prompts: 2 and 6)")}
# Pilot ratings (one author, first design of the rating pages, song -> image pairs, rank 1, scale 1-5)
PILOT = [("Graph shared space", 3.38), ("Graph profiles", 3.36), ("Combined profiles", 3.00),
         ("Text profiles", 2.50), ("Text shared space", 2.43), ("Random image", 1.86)]

IMAGE_GROUPS = [
    ("Proposed graph methods", [
        ("M0", "M0: colours", "The image's palette matched to graph colours; aesthetics ranked by closeness to those colours in the graph space", "no"),
        ("M1", "M1: colours + motifs", "Detected motifs (and colours) mapped through the graph to aesthetics, with a hubness correction; validation keeps motifs only", "no"),
        ("M2", "M2: graph projection", "Learns to map the CLIP image vector into the RDF2Vec graph space", "yes"),
        ("M2_pair", "M2-pair: graph pair classifier", "Small network scoring \"does this image match this aesthetic's graph vector?\"", "yes"),
        ("M3", "M3: M1 + M2", "Combination of M1 and M2, weights chosen on validation", "yes"),
        ("M4", "M4: CLIP + graph", "CLIP + graph smoothing combined with M3 (weights 0.6 and 0.4, chosen on validation)", "yes")]),
    ("Graph-free counterparts (same inputs and training; text vectors instead of graph vectors)", [
        ("image_text_projection", "Text projection", "Learns to map the image into the text-embedding space of the aesthetics", "yes"),
        ("image_text_pair", "Text pair classifier", "Small network scoring \"does this image match this aesthetic's text vector?\"", "yes")]),
    ("Reference baselines", [
        ("random", "Random ranking", "Chance level: the expected score of a random ordering of the 1,023 aesthetics", "no"),
        ("frequency", "Frequency", "Ignores the image: every image gets the same ranking, the aesthetics ordered by how often they occur in training (how much a score gets from popular labels alone)", "counts only"),
        ("linear", "Linear classifier", "One classifier per aesthetic on the CLIP image vector; cannot rank aesthetics without training images", "yes"),
        ("clip_prompts", "CLIP prompts", "Zero-shot: compares the image with the text \"{name} aesthetic. {definition}\"", "no"),
        ("clip_graph", "CLIP + graph smoothing (earlier method)", "CLIP prompts, each score smoothed with the aesthetic's 10 nearest graph neighbours", "no"),
        ("llm_gemini", "Gemini (LLM, closed)", "Sees the image and all 1,023 names; returns a top 10 with an explanation", "no"),
        ("llm_gemma", "Gemma (LLM, open weights)", "The same", "no")])]
SONG_GROUPS = [
    ("Proposed graph methods", [
        ("S0", "S0: sound concepts", "The song's sound concepts (tempo, mood, genre…) matched to the concepts the graph links to each aesthetic", "training-song links only"),
        ("S2", "S2: graph projection", "Learns to map the 2,008 descriptors into the RDF2Vec graph space", "yes"),
        ("S2_pair", "S2-pair: graph pair classifier", "Small network scoring \"does this song match this aesthetic's graph vector?\"", "yes"),
        ("S3", "S3: S0 + S2", "Combination of S0 and S2 (weight on S2 0.6, 0.5 and 0.6 for the 3 seeds, chosen on validation)", "yes")]),
    ("Graph-free counterparts (same inputs and training; text vectors instead of graph vectors)", [
        ("S1", "S1: text projection", "Learns to map the descriptors into the text-embedding space of the aesthetics", "yes"),
        ("S1_pair", "S1-pair: text pair classifier", "Small network scoring \"does this song match this aesthetic's text vector?\"", "yes")]),
    ("Reference baselines", [
        ("random", "Random ranking", "Chance level", "no"),
        ("frequency", "Frequency", "Ignores the song: the same ranking for every song, the aesthetics ordered by how often they occur in training", "counts only"),
        ("linear", "Linear classifier", "One classifier per aesthetic on the descriptors; cannot rank aesthetics without training songs", "yes"),
        ("llm_gemini", "Gemini (LLM, closed)", "Gets the descriptor values as text (no audio, no title or artist)", "no"),
        ("llm_gemma", "Gemma (LLM, open weights)", "The same", "no")])]
RETRIEVAL_GROUPS = [
    ("Proposed graph routes", [
        ("graph_shared", "Graph shared space", "The image's and the song's projected vectors (M2, S2), compared directly in the graph space"),
        ("graph_profiles", "Graph profiles", "The image's M2 scores compared with the song's S2 scores, over all aesthetics"),
        ("combined_profiles", "Combined profiles", "M3 scores against S3 scores"),
        ("graph_pair_profiles", "Graph pair profiles", "M2-pair scores against S2-pair scores")]),
    ("Graph-free counterparts", [
        ("text_shared", "Text shared space", "The projected vectors compared in the text space"),
        ("text_profiles", "Text profiles", "Text-projection scores against S1 scores"),
        ("text_pair_profiles", "Text pair profiles", "Text pair-classifier scores against S1-pair scores")]),
    ("Reference baselines", [
        ("linear_profiles", "Linear-classifier profiles", "The linear classifiers' probabilities over the aesthetics they cover (others 0)"),
        ("gemini_profiles", "Gemini profiles", "Gemini's returned top 10 as weights 10 down to 1, every other aesthetic 0"),
        ("gemma_profiles", "Gemma profiles", "The same for Gemma"),
        ("joint_space", "Learned joint space", "Image and song projected into a space trained to bring items with a shared label together (no graph, no text)")]),
    ("Controls: top-10 profiles (the LLMs' rank rule applied to the dense profiles)", [
        ("graph_profiles_top10", "Graph profiles, top 10", "M2 and S2 cut to their top 10, weights 10 down to 1"),
        ("combined_profiles_top10", "Combined profiles, top 10", "The same for M3 and S3"),
        ("text_profiles_top10", "Text profiles, top 10", "The same for the text projections"),
        ("linear_profiles_top10", "Linear profiles, top 10", "The same for the linear classifiers")])]


def esc(x):
    return html.escape(str(x))


def table(header, rows, width=True):
    """rows: lists of cells, or ("group", title) for a group row. A cell is text or (text, bold)."""
    out = [f'<table style="border-collapse:collapse;{" width:100%;" if width else ""}">',
           "<tr>" + "".join(f'<th style="{HEAD}">{esc(h)}</th>' for h in header) + "</tr>"]
    for r in rows:
        if isinstance(r, tuple) and r[0] == "group":
            out.append(f'<tr><td colspan="{len(header)}" style="{GROUP}">{esc(r[1])}</td></tr>')
            continue
        cells = []
        for c in r:
            text, bold = c if isinstance(c, tuple) else (c, False)
            cells.append(f'<td style="{B}">{"<b>" if bold else ""}{esc(text)}{"</b>" if bold else ""}</td>')
        out.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(out) + "\n</table>"


HUMAN_GROUPS = [("Proposed graph routes", ("graph_shared", "graph_profiles", "combined_profiles")),
                ("Graph-free counterparts", ("text_shared", "text_profiles")),
                ("Reference baselines (second round, song queries only)", ("linear_profiles", "gemini_profiles", "gemma_profiles")),
                ("Control", ("random",))]


def human_ratings():
    """The raters' ratings (human_eval.py analyse) -> (section html, finding html), or None before any rating."""
    d = os.path.join(RESULTS, "human_eval")
    with open(os.path.join(d, "agreement.json"), encoding="utf-8") as f:
        ag = json.load(f)
    if not ag.get("raters"):
        return None
    with open(os.path.join(d, "summary.csv"), encoding="utf-8") as f:
        S = {(r["method"], r["direction"]): r for r in csv.DictReader(f)}
    with open(os.path.join(d, "paired.csv"), encoding="utf-8") as f:
        P = {(r["method"], r["against"]): r for r in csv.DictReader(f)}
    name = {k: n for _, ms in RETRIEVAL_GROUPS for k, n, _ in ms} | {"random": "Random image or song"}
    sq, iq = "songs->commons_test", "commons_test->songs"
    cols = [(sq, "first"), (sq, "mean_top_k"), (sq, "share_4_or_5"), (iq, "first"), (iq, "share_4_or_5")]

    def val(m, direction, c):
        r = S.get((m, direction))
        return None if r is None else float(r["mean_random"] or r["mean_rank_1"]) if c == "first" else float(r[c])

    methods = [m for _, ms in HUMAN_GROUPS[:-1] for m in ms]
    best = [max(v for m in methods if (v := val(m, *col)) is not None) for col in cols]
    rows = []
    for g, ms in HUMAN_GROUPS:
        rows.append(("group", g))
        for m in ms:
            cells = [name[m]]
            for i, col in enumerate(cols):
                v = val(m, *col)
                cells.append("—" if v is None else (f"{v:.0%}" if col[1] == "share_4_or_5" else f"{v:.2f}",
                                                    m != "random" and v == best[i]))
            rows.append(cells)
    ci = lambda r, p: (f'{float(r[p + "_difference"]):+.2f} [{float(r[p + "_ci_low"]):+.2f}, {float(r[p + "_ci_high"]):+.2f}]',
                       float(r[p + "_ci_low"]) > 0 or float(r[p + "_ci_high"]) < 0)
    comparisons = [("Against the random control", [(m, "random") for m in methods]),
                   ("Graph route against its text counterpart", [("graph_profiles", "text_profiles"),
                                                                 ("graph_shared", "text_shared")]),
                   ("Second-round baselines against the graph profiles", [(m, "graph_profiles") for m in HUMAN_GROUPS[2][1]])]
    prow = []
    for g, pairs in comparisons:
        prow.append(("group", g))
        prow += [[name[a] if b == "random" else f"{name[a]} − {name[b]}", ci(P[(a, b)], "rank_1"), ci(P[(a, b)], "top_k")]
                 for a, b in pairs]
    n_q = {direction: S[("graph_profiles", direction)]["queries"] for direction in (sq, iq)}
    n_comp = sum(len(p) for _, p in comparisons)
    an = ag.get("anchors") or {}
    per_rater = ", ".join(f"{r.replace('rater_', 'rater ')} {v:.2f}" for r, v in ag.get("mean_rating", {}).items())
    html = f"""<h3>Human ratings</h3>
<p>{len(ag['raters'])} raters judged, on a scale of 1 to 5, whether an image and a song belong to the same aesthetic: for
{n_q[sq]} test songs, the top 2 Commons images of each method (pooled), and for {n_q[iq]} Commons test images, the top song
of each method, with one random image or song per query as a control. The LLM and linear-classifier profiles were rated in
a second round on the same song queries. Methods were not shown; a pair found by several methods counts for each; a pair's
rating is the raters' mean. Bold: the best method in each column.</p>
{table(["Method", f"Songs → images ({n_q[sq]} queries): top result", "Mean of top 2", "Rated 4 or 5",
        f"Images → songs ({n_q[iq]} queries): top result", "Rated 4 or 5"], rows)}
<p>Paired differences on the {n_q[sq]} song queries (mean rating difference, 95% bootstrap interval over queries; bold: the
interval excludes 0).</p>
{table(["Comparison", "Top result", "Mean of top 2"], prow)}
<p class="note">Raters {", ".join(r.replace("rater_", "") for r in ag["raters"])} (the rater numbers of the pages).
{ag['pairs_rated']} pairs rated, {ag['pairs_rated_by_2_or_more']} by at least two raters ("can't judge" counts as no
rating). Agreement between raters: Krippendorff's α (ordinal) {ag['krippendorff_alpha_ordinal']:.2f}. Mean
rating: {per_rater}; most of the difference is how often a pair gets 1. The {an.get('pairs', 0)} main-round pairs repeated in the
second round got the same rating {an.get('same_rating') or 0:.0%} of the time (mean absolute difference
{an.get('mean_abs_difference') or 0:.2f}). {n_comp} comparisons × 2 measures and no correction: one or two intervals excluding 0
are expected by chance alone. The image queries are too few for intervals. The pilot (one author, first design of the pages,
other pairs) had rated higher: {", ".join(f"{n} {v:.2f}" for n, v in PILOT)}.</p>"""
    tops = [val(m, sq, "mean_top_k") for m in methods]
    gp = P[("graph_profiles", "random")]
    finding = (f"The human ratings ({len(ag['raters'])} raters, {n_q[sq]} song queries) judge most retrieved pairs not to "
               f"share an aesthetic: a method's top 2 averages {min(tops):.2f}–{max(tops):.2f} of 5, the random control "
               f"{val('random', sq, 'first'):.2f}. The graph profiles' top result is rated highest "
               f"({val('graph_profiles', sq, 'first'):.2f}, {float(gp['rank_1_difference']):+.2f} over random, interval "
               f"{float(gp['rank_1_ci_low']):+.2f} to {float(gp['rank_1_ci_high']):+.2f}), but with {n_q[sq]} queries no "
               "method is reliably above random, and no graph–text difference holds once the number of comparisons is "
               "taken into account.")
    return html, finding


def load_metrics():
    m = {}
    with open(os.path.join(RESULTS, "prediction_metrics.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["mean"]:
                m[(r["method"], r["set"], r["subset"], r["metric"])] = r
    return m


def random_scores(items, k=10):
    """Expected MRR, hits@1 and hits@k of a uniformly random ranking of the candidates."""
    n = len(candidates())
    rr, hits1, hits = [], [], []
    for it in items:
        L = len(it["labels"])
        total = comb(n, L)
        rr.append(sum(comb(n - r, L - 1) / total / r for r in range(1, n - L + 2)))
        hits1.append(L / n)
        hits.append(1 - comb(n - L, k) / comb(n, k))
    return float(np.mean(rr)), float(np.mean(hits1)), float(np.mean(hits))


def probe_rows():
    """The Gemini title-and-artist probe, if it has run (llm_baseline.py --identity)."""
    path = os.path.join(RESULTS, "llm_identity_probe.json")
    if not os.path.exists(path):
        return [["Does Gemini do better on songs when it also gets the title and artist?", "Running"]]
    with open(path, encoding="utf-8") as f:
        p = json.load(f)
    a, b = p["with title and artist"], p["descriptors only"]
    return [["Does Gemini do better on songs when it also gets the title and artist? (probe, not a fair comparison: the "
             "model has probably read the Aesthetics Wiki song lists)",
             f"On {p['songs']} random test songs: MRR {a['mrr']:.3f} with title and artist against {b['mrr']:.3f} with the "
             f"descriptors only (hits@10 {a['hits@10']:.3f} against {b['hits@10']:.3f})"]]


RAG_SETS = [("commons_test", "Commons"), ("songs_test", "songs"), ("arena_test", "Are.na")]
RAG_PATH = os.path.join(RESULTS, "graphrag_comparison.json")


def graphrag_sets():
    if not os.path.exists(RAG_PATH):
        return {}
    with open(RAG_PATH, encoding="utf-8") as f:
        return json.load(f)


def graphrag_section():
    """Graph-RAG against text-RAG and the LLMs alone (graphrag_compare.py) -> (section html, finding html), or None."""
    G = graphrag_sets()
    if not G:
        return None
    ci = lambda d: (f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]", d[1] > 0 or d[2] < 0)
    parts = ["""<h2>6b. Graph knowledge as LLM context (graph-RAG)</h2><p>Added 14 December 2026, after the first results
(exploratory): does the graph help an LLM? Instead of all the aesthetic names, the model gets a shortlist of 30
candidates, the aesthetics ranked highest by our best graph method (M4 for images, S3 for songs; seed 1), in alphabetical
order, each with its <b>graph facts</b> (colours, motifs, activities, values, period, place of origin, sounds, music
genres and related aesthetics, at most 400 characters) or, as the graph-free control, its <b>text description</b> (the
text the text projection uses, also 400 characters). The model may still rank an aesthetic outside the shortlist (an
override, which counts). Aesthetics with a sexual or fetish theme are never listed, and items with only such labels are
not sent, so every method is scored here on the same, slightly smaller set of items. Songs get their title and artist in
both RAG prompts, as in the <i>titled</i> run, which is therefore their baseline; the plain LLM baseline gets the
descriptors only. MRR; differences with 95% paired bootstrap intervals over items (bold: the interval excludes 0).</p>"""]
    for s_, name in RAG_SETS:
        if s_ not in G:
            continue
        g = G[s_]
        songs = s_.startswith("songs")
        base = [k for k in g["methods"] if "(seed 1)" in k][0]
        rows_ = [("Graph-RAG (shortlist + graph facts)", "graphrag"), ("Text-RAG (shortlist + text description)", "textrag"),
                 ("LLM alone, all names" + (", descriptors only" if songs else ""), "llm")]
        if songs:
            rows_.append(("LLM alone, all names, title and artist added (titled)", "titled"))
        subs = [s for s in ("all", "held_out") if s in g]
        head = ["Method"] + [f"{m}, {'all' if s == 'all' else 'held-out'} ({g[s]['items']})"
                             for s in subs for m in ("Gemini", "Gemma")]
        rows = [[label, *[f"{g[s]['mean'][f'{v}_{m}']['mrr']:.3f}" for s in subs for m in ("gemini", "gemma")]]
                for label, v in rows_]
        rows.append([f"{base.split()[0]} alone (the shortlist method, seed 1)",
                     *[f"{g[s]['mean'][base]['mrr']:.3f}" for s in subs for _ in ("gemini", "gemma")]])
        rows.append(["Shortlist holds a recorded aesthetic", *[f"{g[s]['shortlist_has_label']:.0%}" for s in subs
                                                               for _ in ("gemini", "gemma")]])
        parts.append(f"<h3>{name.capitalize() if name != 'Are.na' else name} (test)</h3>" + table(head, rows))
        pairs = [("Graph facts − text description", "graphrag_{m} - textrag_{m}"),
                 ("Graph-RAG − LLM alone" + (" (titled; same input)" if songs else ""),
                  "graphrag_{m} - titled_{m}" if songs else "graphrag_{m} - llm_{m}"),
                 ("Text-RAG − LLM alone", None if songs else "textrag_{m} - llm_{m}"),
                 (f"Graph-RAG − {base.split()[0]} alone", "graphrag_{m} - " + base)]
        drows = []
        for label, key in pairs:
            if key is None:
                continue
            cells = [ci(g[s]["differences"][key.format(m=m)]["mrr"]) for s in subs for m in ("gemini", "gemma")
                     if key.format(m=m) in g[s]["differences"]]
            if cells:
                drows.append([label, *cells])
        parts.append(table(["MRR difference"] + head[1:], drows))
        o = g["overrides"]
        parts.append(f"""<p class="note">Overrides (the first answer outside the shortlist): graph-RAG Gemini
{o['graphrag_gemini']['items_with_first_outside']:.1%} of the items (right {o['graphrag_gemini']['first_outside_right'] or 0:.0%}
of the time), text-RAG Gemini {o['textrag_gemini']['items_with_first_outside']:.1%}
({o['textrag_gemini']['first_outside_right'] or 0:.0%}), graph-RAG Gemma {o['graphrag_gemma']['items_with_first_outside']:.1%}
({o['graphrag_gemma']['first_outside_right'] or 0:.0%}), text-RAG Gemma {o['textrag_gemma']['items_with_first_outside']:.1%}
({o['textrag_gemma']['first_outside_right'] or 0:.0%}). {o['graphrag_gemini']['items_label_not_in_shortlist']} items have no
recorded aesthetic in the shortlist.</p>""")
        if songs:
            parts.append("""<p class="note">Of graph-RAG Gemini's 16 right first answers from outside the shortlist (10 on
held-out aesthetics), 12 name an aesthetic listed among the related aesthetics in a shortlisted aesthetic's graph facts;
none of text-RAG Gemini's 4 is named in the descriptions (name matching, indicative).</p>""")
    c, s, a = G.get("commons_test"), G.get("songs_test"), G.get("arena_test")
    m = lambda g_, k, sub="all": f"{g_[sub]['mean'][k]['mrr']:.3f}"
    finding = "<li><b>Graph knowledge as LLM context (graph-RAG, exploratory):</b> "
    if c:
        finding += (f"on Commons the shortlist with context lifts Gemma (MRR {m(c, 'llm_gemma')} → {m(c, 'graphrag_gemma')}) "
                    f"but lowers Gemini ({m(c, 'llm_gemini')} → {m(c, 'graphrag_gemini')}; on held-out aesthetics "
                    f"{m(c, 'llm_gemini', 'held_out')} → {m(c, 'graphrag_gemini', 'held_out')}): the shortlist holds a "
                    f"recorded aesthetic for only {c['all']['shortlist_has_label']:.0%} of the images and Gemini rarely "
                    "looks beyond it. ")
    if a:
        finding += (f"On Are.na the shortlist holds a recorded aesthetic for only {a['all']['shortlist_has_label']:.0%} of "
                    f"the images and lowers both models (Gemini {m(a, 'llm_gemini')} → {m(a, 'graphrag_gemini')}, Gemma "
                    f"{m(a, 'llm_gemma')} → {m(a, 'graphrag_gemma')}). ")
    if s:
        finding += (f"For songs (title and artist given), graph-RAG is below the titled run for both models (Gemini "
                    f"{m(s, 'titled_gemini')} → {m(s, 'graphrag_gemini')}, Gemma {m(s, 'titled_gemma')} → "
                    f"{m(s, 'graphrag_gemma')}; text-RAG Gemma {m(s, 'textrag_gemma')}); the shortlist holds a recorded "
                    f"aesthetic for only {s['all']['shortlist_has_label']:.0%} of the songs. ")
    finding += ("Graph facts are no better than text descriptions overall" +
                (f" (worse for Gemma on songs: {m(s, 'textrag_gemma')} → {m(s, 'graphrag_gemma')}), except for Gemini on "
                 f"the songs of held-out aesthetics ({m(s, 'textrag_gemini', 'held_out')} → "
                 f"{m(s, 'graphrag_gemini', 'held_out')}), where it often follows the related-aesthetics links outside the "
                 "shortlist" if s else "") + ". Both RAG variants are above the shortlist method alone" +
                (" (for songs partly through the title and artist, which the shortlist method does not get)" if s else "") +
                ".</li>")
    return "\n".join(parts), finding


def main():
    M = load_metrics()
    val = lambda m, s, sub="all", met="mrr": float(M[(m, s, sub, met)]["mean"]) if (m, s, sub, met) in M else None
    n_items = lambda m, s, sub: int(M[(m, s, sub, "mrr")]["items"]) if (m, s, sub, "mrr") in M else None
    f3 = lambda x: "pending" if x is None else f"{x:.3f}"
    sets = {s: items_of(s) for s in ("commons_train", "commons_val", "commons_test", "songs_train", "songs_val", "songs_test")}
    rand = {"commons_test": random_scores(sets["commons_test"]), "songs_test": random_scores(sets["songs_test"])}
    rand_ho = {"commons_test": random_scores([it for it in sets["commons_test"] if it["held_out"]]),
               "songs_test": random_scores([it for it in sets["songs_test"] if it["held_out"]])}
    n_aes = {s: len({a for it in v for a in it["labels"]}) for s, v in sets.items()}
    with open(os.path.join(DATA, "pool", "handcheck", "withheld.csv"), encoding="utf-8") as f:
        withheld = sum(1 for r in csv.DictReader(f) if r["set"] == "commons_test")
    ho_img = sum(it["held_out"] for it in sets["commons_test"])
    ho_song = sum(it["held_out"] for it in sets["songs_test"])
    not_gemini = n_items("M2", "commons_test", "all (not chosen by Gemini)")

    def result_rows(groups, s, cols, rand_vals, missing="pending"):
        values = {key: ([rand_vals.get(c) for c in cols] if key == "random" else [val(key, s, sub, met) for sub, met in cols])
                  for _, methods in groups for key, *_ in methods}
        best = [max((v[i] for k, v in values.items() if k != "random" and v[i] is not None), default=None)
                for i in range(len(cols))]
        show = lambda x: missing if x is None else f"{x:.3f}"
        rows = []
        for title, methods in groups:
            rows.append(("group", title))
            for key, name, *_ in methods:
                v = values[key]
                if key == "random":
                    rows.append([name] + ["—" if x is None else f"{x:.3f}" for x in v])
                    continue
                r = M.get((key, s, *cols[0]))
                first = show(v[0]) if v[0] is None or not r["ci_low"] else \
                    f"{v[0]:.3f} [{float(r['ci_low']):.3f}–{float(r['ci_high']):.3f}]"
                rows.append([name, (first, v[0] is not None and v[0] == best[0])] +
                            [(show(x), x is not None and x == best[i + 1]) for i, x in enumerate(v[1:])])
        return rows

    def relaxed(groups, s, missing="pending"):
        return ("<p><b>Relaxed scores</b> (secondary; the strict scores above are primary). <i>Subgenre</i>: a direct "
                "parent or subgenre of a recorded aesthetic also counts (vibe:hasSubgenre; in nDCG it gains 0.5, a recorded "
                "aesthetic 1). <i>Related</i>: any aesthetic one hop from a recorded one in the graph also counts (mostly "
                "vibe:relatedTo). The related level is lenient: aesthetics with many links get credit easily, so even the "
                "frequency baseline rises sharply; compare methods with it, not with the strict scores.</p>" +
                table(["Method", "Subgenre MRR [95% CI]", "Subgenre Hits@1", "Subgenre Hits@10", "Subgenre nDCG@10",
                       "Related MRR", "Related Hits@1"],
                      result_rows(groups, s, [("all", "mrr_sub"), ("all", "hits@1_sub"), ("all", "hits@10_sub"),
                                              ("all", "ndcg@10_sub"), ("all", "mrr_rel"), ("all", "hits@1_rel")], {},
                                  missing)))

    rv = lambda s, r, rho: {("all", "mrr"): r[0], ("all", "hits@1"): r[1], ("all", "hits@10"): r[2], ("held_out", "mrr"): rho[0]}
    arena = ("M2", "arena_test", "all", "mrr") in M
    if arena:
        sets["arena_test"] = items_of("arena_test")
        n_aes["arena_test"] = len({a for it in sets["arena_test"] for a in it["labels"]})
        rand["arena_test"] = random_scores(sets["arena_test"])
    qc = []
    if os.path.exists(os.path.join(RESULTS, "quality_check", "summary.csv")):
        with open(os.path.join(RESULTS, "quality_check", "summary.csv"), encoding="utf-8") as f:
            qc = list(csv.DictReader(f))
    human = human_ratings()
    pending = [x for x, done in (("the Are.na results", arena), ("the human ratings", human)) if not done]
    pending += [f"graph-RAG on {name}" for s_, name in RAG_SETS if s_ not in graphrag_sets()]

    parts = [f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Preliminary results</title>
<style>
body {{ margin:24px auto; max-width:980px; padding:0 16px; background:#ffffff; color:#000000; font:11pt/1.45 Arial, sans-serif; }}
h1 {{ font-size:18pt; margin:0 0 4px; }} h2 {{ font-size:14pt; margin:24px 0 8px; }} h3 {{ font-size:12pt; margin:16px 0 6px; }}
p, li {{ margin:4px 0; }} .note {{ color:#444444; font-size:10pt; }}
</style></head><body>
<h1>Preliminary results: graph-based aesthetic prediction and cross-modal retrieval</h1>
<p class="note">Status on {time.strftime('%d %B %Y, %H:%M')}. Not in this report yet: {" and ".join(pending) or "nothing"}.</p>"""]

    parts.append("<h2>1. Data</h2>")
    parts.append(table(["Set", "Items", "Aesthetics", "Notes"], [
        ["Candidate aesthetics", f"{len(candidates()):,}", "—", "The same list, in the same order, for every method"],
        ["Commons, training", f"{len(sets['commons_train']):,} images", n_aes["commons_train"],
         "Wikimedia Commons pool, images proposed by Gemini (hand-checked by sample), Commons and Flickr images added by hand"],
        ["Commons, validation", f"{len(sets['commons_val']):,} images", n_aes["commons_val"], "Used for every choice (weights, hyperparameters)"],
        ["Commons, test", (f"{len(sets['commons_test']):,} images", True), n_aes["commons_test"],
         f"{withheld} images withheld by the content check; {ho_img} images of held-out aesthetics; {not_gemini} not chosen by Gemini"],
        ["Songs, training", f"{len(sets['songs_train']):,}", n_aes["songs_train"], "Songs with AcousticBrainz descriptors, split by artist group"],
        ["Songs, validation", f"{len(sets['songs_val']):,}", n_aes["songs_val"], ""],
        ["Songs, test", (f"{len(sets['songs_test']):,}", True), n_aes["songs_test"], f"{ho_song} songs of held-out aesthetics"],
        ["Are.na, test", f"{len(sets['arena_test']):,} images" if arena else "14,500 images",
         n_aes["arena_test"] if arena else 50,
         "Independent benchmark (moodboard images, never stored; a 998-image sample sent to Gemini and Gemma with the owner's approval)" if arena else "Independent benchmark; not in this report yet"]]))
    parts.append("""<p class="note"><b>Graph:</b> the experimental knowledge graph with the hand-checked near-synonym motif
links; RDF2Vec trained with 3 seeds, and every result that uses it is the mean over the seeds. <b>Held-out:</b> the 15
aesthetics removed from all training before the split (the zero-shot case). <b>Metrics:</b> MRR, the mean reciprocal
rank of the first correct aesthetic (1 = always ranked first); hits@k, the share of items with a correct aesthetic among
the top k. <b>Relaxed</b> (secondary, every results table): a direct parent or subgenre of a recorded aesthetic also
counts; <b>related</b> (secondary, more lenient): any aesthetic one hop from a recorded one in the graph counts. 95%
intervals are bootstrap intervals over items. The best value of each column is in bold (reference rows
excluded).</p>""")

    parts.append("<h2>2. Methods</h2><p>Three roles: the <b>proposed graph methods</b>; their <b>graph-free counterparts</b>, "
                 "which get the same inputs and training but text vectors of the aesthetics instead of graph vectors (the fair "
                 "test of whether the graph helps); and <b>reference baselines</b>, simple, strong or pretrained alternatives.</p>")
    for title, groups in (("Image methods", IMAGE_GROUPS), ("Song methods", SONG_GROUPS)):
        rows = []
        for g, methods in groups:
            rows.append(("group", g))
            rows += [[name, desc, trained] for _, name, desc, trained in methods]
        parts.append(f"<h3>{title}</h3>" + table(["Method", "What it does", "Trained on labels"], rows))
    rows = []
    for g, methods in RETRIEVAL_GROUPS:
        rows.append(("group", g))
        rows += [[name, desc] for _, name, desc in methods]
    parts.append("<h3>Retrieval methods (image to song and song to image)</h3>" + table(["Method", "What is compared"], rows))

    parts.append(f"<h2>3. Image results (Commons test, {len(sets['commons_test'])} images)</h2>")
    parts.append(table(["Method", "MRR [95% CI]", "Hits@1", "Hits@10", f"Held-out MRR ({ho_img})",
                        f"MRR, not chosen by Gemini ({not_gemini})"],
                       result_rows(IMAGE_GROUPS, "commons_test", [("all", "mrr"), ("all", "hits@1"), ("all", "hits@10"),
                                   ("held_out", "mrr"), ("all (not chosen by Gemini)", "mrr")],
                                   rv("commons_test", rand["commons_test"], rand_ho["commons_test"]))))
    parts.append(relaxed(IMAGE_GROUPS, "commons_test"))
    llm_val = [("Gemini", "llm_gemini"), ("Linear classifier", "linear"), ("Gemma", "llm_gemma"), ("M4", "M4"),
               ("CLIP + graph smoothing", "clip_graph"), ("M3", "M3")]
    n_llm = n_items("llm_gemini", "commons_val", "all (llm items)")
    if n_llm:
        parts.append(f"<p><b>LLMs on validation</b> (the same {n_llm} validation images for every method, MRR):</p>")
        parts.append(table([n for n, _ in llm_val], [[f3(val(k, "commons_val", "all (llm items)")) for _, k in llm_val]], width=False))

    parts.append(f"<h2>4. Song results (test, {len(sets['songs_test'])} songs)</h2>")
    parts.append(table(["Method", "MRR [95% CI]", "Hits@1", "Hits@10", f"Held-out MRR ({ho_song})"],
                       result_rows(SONG_GROUPS, "songs_test", [("all", "mrr"), ("all", "hits@1"), ("all", "hits@10"),
                                   ("held_out", "mrr")], rv("songs_test", rand["songs_test"], rand_ho["songs_test"]))))
    parts.append(relaxed(SONG_GROUPS, "songs_test"))
    if arena:
        n_seen, n_unseen = n_items("M2", "arena_test", "seen"), n_items("M2", "arena_test", "unseen")
        parts.append(f"<h2>4b. Are.na results (test, {len(sets['arena_test']):,} images, {n_aes['arena_test']} aesthetics)</h2>"
                     "<p>Moodboard images from Are.na channels (image blocks only); nothing was trained or chosen on them. "
                     "The LLMs answer a fixed sample of the images (Are.na agreed on 11 December 2026), so they are compared "
                     "with every method on that sample, in the second table.</p>")
        no_llm = [(g, [m for m in ms if not m[0].startswith("llm_")]) for g, ms in IMAGE_GROUPS]
        parts.append(table(["Method", "MRR [95% CI]", "Hits@1", "Hits@10", f"Seen in Commons training ({n_seen:,})",
                            f"Unseen in Commons training ({n_unseen:,})"],
                           result_rows(no_llm, "arena_test", [("all", "mrr"), ("all", "hits@1"), ("all", "hits@10"),
                                       ("seen", "mrr"), ("unseen", "mrr")],
                                       {("all", "mrr"): rand["arena_test"][0], ("all", "hits@1"): rand["arena_test"][1],
                                        ("all", "hits@10"): rand["arena_test"][2]}, missing="not run")))
        parts.append(relaxed(no_llm, "arena_test", missing="not run"))
        n_llm_a = n_items("M2", "arena_test", "all (llm items)")
        if n_llm_a and ("llm_gemini", "arena_test", "all (llm items)", "mrr") in M:
            parts.append(f"<h3>Are.na, the LLM sample ({n_llm_a:,} images answered by both LLMs)</h3><p>20 images per "
                         "aesthetic, drawn at random among the images the content filter passed; every method scored on "
                         "exactly these images.</p>")
            parts.append(table(["Method", "MRR [95% CI]", "Hits@1", "Hits@10",
                                f"Seen in Commons training ({n_items('M2', 'arena_test', 'seen (llm items)'):,})",
                                f"Unseen in Commons training ({n_items('M2', 'arena_test', 'unseen (llm items)'):,})"],
                               result_rows(IMAGE_GROUPS, "arena_test",
                                           [("all (llm items)", "mrr"), ("all (llm items)", "hits@1"),
                                            ("all (llm items)", "hits@10"), ("seen (llm items)", "mrr"),
                                            ("unseen (llm items)", "mrr")], {}, missing="—")))

    retr = {}
    for s in SEEDS:
        with open(os.path.join(RESULTS, f"retrieval__seed{s}.json"), encoding="utf-8") as f:
            for k, v in json.load(f)["results"].items():
                retr.setdefault(k, []).append(v)
    mean = lambda k, met: float(np.mean([v[met] for v in retr[k]])) if k in retr else None

    def retrieval_rows(image_set, missing="pending"):
        cols = [(f"songs->{image_set}", "recall@10"), (f"songs->{image_set}", "ndcg@10"),
                (f"songs->{image_set}", "ndcg@10_sub"), (f"{image_set}->songs", "recall@10"),
                (f"{image_set}->songs", "ndcg@10"), (f"{image_set}->songs", "ndcg@10_sub")]
        allv = {key: [mean(f"{key} | {d}", met) for d, met in cols] for _, ms in RETRIEVAL_GROUPS for key, *_ in ms}
        best = [max((v[i] for v in allv.values() if v[i] is not None), default=None) for i in range(len(cols))]
        rows = []
        for g, methods in RETRIEVAL_GROUPS:
            rows.append(("group", g))
            rows += [[name] + [(missing if x is None else f"{x:.3f}", x is not None and x == best[i])
                               for i, x in enumerate(allv[key])] for key, name, _ in methods]
        return rows

    q = retr["graph_profiles | songs->commons_test"][0], retr["graph_profiles | commons_test->songs"][0]
    zero = [v[0]["ties"]["zero_similarity"] for k, v in retr.items() if "commons_test" in k and v[0].get("ties")]
    head = ["Method", "Songs → images, recall@10", "nDCG@10", "nDCG@10 relaxed", "Images → songs, recall@10", "nDCG@10",
            "nDCG@10 relaxed"]
    parts.append("<h2>5. Image–song retrieval</h2><p>A candidate counts as relevant when it shares a recorded aesthetic "
                 "with the query. Relaxed nDCG (secondary): a candidate whose aesthetic is a direct parent or subgenre of a "
                 "query aesthetic gains 0.5; it is averaged over the queries with any such candidate, which are more than for the "
                 "strict nDCG and have more candidates to find, so it can be lower than the strict value. Mean of 3 seeds.</p>")
    parts.append(table(head, retrieval_rows("commons_test")))
    parts.append(f"""<p class="note">{q[0]['queries_without_relevant']} of the {q[0]['queries']} song queries and
{q[1]['queries_without_relevant']} of the {q[1]['queries']} image queries have no candidate sharing a recorded aesthetic, so
this benchmark covers only part of the queries; the human ratings are the main evidence. Top-10 profiles tie often: for
{min(zero):.0%}–{max(zero):.0%} of the image–song pairs the similarity is exactly 0; ties are broken by candidate order,
which does not depend on the labels.</p>""" if zero else "")
    if arena:
        parts.append("<h3>Are.na images and test songs</h3>")
        parts.append(table(head, retrieval_rows("arena_test", missing="not run")))
    if human:
        parts.append(human[0])
    else:
        parts.append("<p><b>Human ratings, pilot only</b> (one author, first design of the rating pages, song → image pairs, "
                     "the methods' top result, scale 1 to 5). The raters' ratings (both rounds) are pending.</p>")
        parts.append(table(["Method", "Mean rating"], [[n, f"{v:.2f}"] for n, v in PILOT], width=False))

    sel = []
    for s in SEEDS:
        with open(os.path.join(RESULTS, f"selection_image_graph_seed{s}.json"), encoding="utf-8") as f:
            sel.append(json.load(f)["M1_motif_weight"])
    t = lambda m, s="commons_test": f3(val(m, s))
    parts.append("<h2>6. Ablations: what each part of a method contributes</h2>")
    parts.append(table(["Ablation", "Result (test MRR)"], [
        ["Graph structure in RDF2Vec: walks start only from aesthetics (only aesthetics embedded)",
         f"M2 {t('M2')} → {t('M2_aesthetics_only')}; S2 {t('S2', 'songs_test')} → {t('S2_aesthetics_only', 'songs_test')}: "
         "the colour, motif and sound structure of the graph matters"],
        ["M4 = CLIP + graph smoothing + M3", f"CLIP + graph smoothing alone {t('clip_graph')}, M3 alone {t('M3')}, together {t('M4')}"],
        ["M3 = M1 + M2", f"M1 alone {t('M1')}, M2 alone {t('M2')}, together {t('M3')}"],
        ["S3 = S0 + S2", f"S0 alone {t('S0', 'songs_test')}, S2 alone {t('S2', 'songs_test')}, together {t('S3', 'songs_test')}"],
        ["M1 without the hubness correction", f"{t('M1_uncentred')} instead of {t('M1')}; without it, {SIDE['hubness_share']}"],
        ["Colours in M1", f"Validation gives the colours weight {', '.join(f'{1 - w:g}' for w in sel)} (seeds 1–3): they add nothing"]]))

    gpath = os.path.join(RESULTS, "graph_ablation_M4.json")
    if os.path.exists(gpath):
        with open(gpath, encoding="utf-8") as f:
            gab = json.load(f)
        ci = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
        parts.append("<h3>Graph ablation of M4</h3><p>The graph enters M4 in three places; each is replaced by its "
                     "graph-free counterpart or removed, and every combination weight is chosen again on validation. "
                     "Test MRR, mean of 3 seeds; the difference is M4 minus the variant, with a 95% paired bootstrap "
                     "interval over images (positive: the graph helps).</p>")
        parts.append(table(["Variant", "Commons", "Are.na", "Are.na, unseen in Commons training",
                            "M4 − variant, Commons", "M4 − variant, Are.na"],
                           [[name, f"{r['commons_test']:.3f}", f"{r['arena_test']:.3f}", f"{r['arena_unseen']:.3f}",
                             ci(r["m4_minus_this_commons"]) if "m4_minus_this_commons" in r else "—",
                             ci(r["m4_minus_this_arena"]) if "m4_minus_this_arena" in r else "—"]
                            for name, r in gab.items()]))
        parts.append("""<p class="note">For images, the graph changes M4 by at most about 0.01 MRR: graph smoothing and the
motif matching help a little on Are.na (and the motifs on its unseen aesthetics), the graph target is slightly worse than
the text target there, and on Commons no difference is clear. M4's strength comes from fusing CLIP's zero-shot scores
with a projection trained on labels.</p>""")

    cdir = os.path.join(DATA, "variants", "complex", "results")
    if os.path.exists(os.path.join(cdir, "prediction_metrics.csv")):
        with open(os.path.join(cdir, "prediction_metrics.csv"), encoding="utf-8") as f:
            CM = {(r["method"], r["set"], r["subset"], r["metric"]): r for r in csv.DictReader(f) if r["mean"]}
        cell = lambda D, m, s_: (f"{float(D[(m, s_, 'all', 'mrr')]['mean']):.3f} [{float(D[(m, s_, 'all', 'mrr')]['ci_low']):.3f}–"
                                 f"{float(D[(m, s_, 'all', 'mrr')]['ci_high']):.3f}]" if (m, s_, "all", "mrr") in D else "—")
        rows = []
        for set_name, s_, methods, free in (
                ("Commons", "commons_test", [("M1: colours + motifs", "M1"), ("M2: graph projection", "M2"),
                                             ("M2-pair", "M2_pair"), ("M3", "M3"), ("CLIP + graph smoothing", "clip_graph"),
                                             ("M4", "M4")], {"M2": "image_text_projection", "M2_pair": "image_text_pair",
                                                             "clip_graph": "clip_prompts"}),
                ("Are.na", "arena_test", [("M2: graph projection", "M2"), ("M3", "M3"), ("M4", "M4")],
                 {"M2": "image_text_projection"}),
                ("Songs", "songs_test", [("S2: graph projection", "S2"), ("S2-pair", "S2_pair"), ("S3", "S3")],
                 {"S2": "S1", "S2_pair": "S1_pair"})):
            rows.append(("group", set_name))
            rows += [[name, cell(M, m, s_), cell(CM, m, s_), cell(M, free[m], s_) if m in free else "—"] for name, m in methods]
        cretr = {}
        for sd in SEEDS:
            with open(os.path.join(cdir, f"retrieval__seed{sd}.json"), encoding="utf-8") as f:
                for k, v in json.load(f)["results"].items():
                    cretr.setdefault(k, []).append(v)
        cmean = lambda k, met: float(np.mean([v[met] for v in cretr[k]])) if k in cretr else None
        rows.append(("group", "Retrieval (songs → images): Commons recall@10; Are.na nDCG@10"))
        for name, key, free in (("Graph shared space", "graph_shared", "text_shared"),
                                ("Graph profiles", "graph_profiles", "text_profiles"),
                                ("Combined profiles", "combined_profiles", None),
                                ("Graph pair profiles", "graph_pair_profiles", "text_pair_profiles")):
            fmt = lambda f_, k: "—" if f_(k[0], k[1]) is None else f"{f_(k[0], k[1]):.3f}"
            for s_, met in (("commons_test", "recall@10"), ("arena_test", "ndcg@10")):
                k = (f"{key} | songs->{s_}", met)
                rows.append([f"{name}, {'Commons' if s_ == 'commons_test' else 'Are.na'}", fmt(mean, k), fmt(cmean, k),
                             fmt(mean, (f"{free} | songs->{s_}", met)) if free else "—"])
        parts.append("<h3>Graph encoder comparison: RDF2Vec (main) and ComplEx</h3><p>The same experimental graph encoded "
                     "with ComplEx, a relation-aware embedding (one vector per relation type, 100 numbers per node as "
                     "RDF2Vec; one setting, not tuned; held-out link prediction MRR 0.28–0.31), and every graph method run "
                     "again with it. Tried after the first results; RDF2Vec stays the main encoder, as planned. Test MRR, "
                     "mean of 3 seeds, 95% bootstrap intervals over items.</p>")
        parts.append(table(["Method", "RDF2Vec (main)", "ComplEx", "Graph-free counterpart"], rows))
        parts.append("""<p class="note">ComplEx raises every method that projects into the graph space (on Commons the graph
projection now matches the text projection; for songs the graph's lead over text grows) and the graph retrieval routes,
and validation agrees (M4 0.521 against 0.492). It breaks M1, which averages motif vectors and looks for nearby aesthetics:
ComplEx vectors are not built for closeness between a motif and an aesthetic. Through M1, M3 and M4 lose on Are.na,
most on its unseen aesthetics.</p>""")

    if ("image_minilm_projection", "commons_test", "all", "mrr") in M:
        mm = lambda m, s_: (f"{val(m, s_):.3f} [{float(M[(m, s_, 'all', 'mrr')]['ci_low']):.3f}–"
                            f"{float(M[(m, s_, 'all', 'mrr')]['ci_high']):.3f}]" if (m, s_, "all", "mrr") in M else "—")
        parts.append("<h3>Graph target against two text targets</h3><p>The same projection (inputs, training data, ridge, "
                     "validation) into three target spaces: the graph (RDF2Vec), the aesthetic texts encoded by CLIP's "
                     "text encoder (the planned text target), and the same texts encoded by all-MiniLM-L6-v2, a text "
                     "encoder unrelated to CLIP (diagnostic, added after the first results). Test MRR.</p>")
        parts.append(table(["Target", "Commons (images)", "Are.na (images)", "Songs"], [
            ["Graph (RDF2Vec): M2 / S2", mm("M2", "commons_test"), mm("M2", "arena_test"), mm("S2", "songs_test")],
            ["Text, CLIP text encoder: text projection / S1", mm("image_text_projection", "commons_test"),
             mm("image_text_projection", "arena_test"), mm("S1", "songs_test")],
            ["Text, MiniLM", mm("image_minilm_projection", "commons_test"), mm("image_minilm_projection", "arena_test"),
             mm("S1_minilm", "songs_test")]]))
        parts.append("""<p class="note">On Commons a text encoder unrelated to CLIP beats the graph target as much as CLIP's
own does, so for images like the training ones the texts are a better target than RDF2Vec. On Are.na only CLIP's text space
holds up: staying in CLIP's space helps the projection generalise to new kinds of images. For songs the graph target beats
both text targets.</p>""")

    gpath = os.path.join(RESULTS, "gemini_embeddings_comparison.json")
    if os.path.exists(gpath):
        with open(gpath, encoding="utf-8") as f:
            ge = json.load(f)
        with open(os.path.join(RESULTS, "gemini_embeddings.json"), encoding="utf-8") as f:
            gsel = json.load(f)
        alphas = {m: sorted({v["alpha"] for v in gsel[m]["seeds"].values()}) for m in ("images", "songs")}
        cell = lambda mod, m: (f"{ge[mod]['mrr'][m]['all']:.3f}", f"{ge[mod]['mrr'][m]['held_out']:.3f}")
        diff = lambda mod, k: [f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for v in (ge[mod]["differences"][k]["all"],
                                                                              ge[mod]["differences"][k]["held_out"])]
        names = {"gemini_embedding": "Gemini embeddings", "gemini_embedding_graph": "Gemini embeddings + graph smoothing",
                 "gemini_embedding_m3": "Gemini embeddings + graph smoothing + M3 (images) / S3 (songs)",
                 "clip_prompts": "CLIP prompts", "clip_graph": "CLIP + graph smoothing", "M4": "M4: CLIP + graph",
                 "S1": "S1: text projection", "S3": "S3: graph projection + sound links", "linear": "Linear classifier",
                 "frequency": "Frequency", "llm_gemini": "Gemini (LLM)", "llm_gemma": "Gemma (LLM)"}
        rows = []
        for mod, title in (("images", "Images (Commons test)"), ("songs", "Songs (test)")):
            rows.append(("group", f"{title}: {ge[mod]['items']} items, {ge[mod]['held_out_items']} with a held-out aesthetic"))
            rows += [[names[m], *cell(mod, m)] for m in ge[mod]["mrr"]]
        parts.append("<h3>Gemini embeddings and the graph</h3><p>Added 14 December 2026, after the first results: does the "
                     "graph improve the embeddings of a strong closed model, as it does a little for CLIP? "
                     "gemini-embedding-2 embeds the aesthetic descriptions, the Commons images (validation and test, "
                     "content-filtered) and the songs (title, artist and descriptors). The graph is added exactly as to "
                     "CLIP: smoothing over the 10 nearest RDF2Vec neighbours (weight α), then fusion with M3 or S3, every "
                     "weight chosen on validation. Test MRR on the items Gemini embedded (mean of 3 seeds where the graph "
                     "is used); the 14 aesthetics with sexual or fetish themes are not embedded.</p>")
        parts.append(table(["Method", "MRR", "Held-out aesthetics"], rows))
        drow = []
        for mod, label in (("images", "Images"), ("songs", "Songs")):
            drow += [[f"{label}: {k.replace('gemini_embedding_m3', 'Gemini + graph + ' + ('M3' if mod == 'images' else 'S3')).replace('gemini_embedding_graph', 'Gemini + graph smoothing').replace('gemini_embedding', 'Gemini embeddings').replace('clip_prompts', 'CLIP prompts')}",
                      *diff(mod, k)] for k in ge[mod]["differences"]]
        parts.append(table(["Paired difference (95% interval)", "All", "Held-out aesthetics"], drow))
        parts.append(f"""<p class="note">For images, validation chose no smoothing (α {", ".join(f"{a:g}" for a in alphas["images"])} for
the 3 seeds; every α above 0 lowered the validation MRR): the graph does not improve Gemini's image embeddings, which are
already better than CLIP's. For songs, smoothing was chosen (α {", ".join(f"{a:g}" for a in alphas["songs"])}) and improves
Gemini's song embeddings on test; fused with S3 they are the best song method. The song embeddings include title and artist
(as the LLM's titled variant), so part of their strength, above all on held-out aesthetics, is knowledge of the song.</p>""")

    rag = graphrag_section()
    if rag:
        parts.append(rag[0])

    parts.append("<h2>7. Curation choices (graph and data, decided on validation)</h2>")
    parts.append(table(["Choice", "Effect"], [
        ["Hand-checked near-synonym motif links (256 \"same\", 92 \"related\") added to the graph",
         f"Small gain on validation ({SIDE['motif_links_validation']} MRR); adopted"],
        ["Content check: test images flagged for sexual, fetish or child content and not cleared by hand",
         f"{withheld} images withheld from the test set for every method (so every method, the LLMs included, is scored on the same images)"]]))

    parts.append("<h2>8. Additional analyses (explored, not adopted)</h2>")
    parts.append(table(["Question", "Finding"], [
        ["Do salient colours help (seven variants: saturation, saliency, more clusters, CLIP colour prompts…)?",
         f"No gain through the graph: only {SIDE['colour_links']} of the {len(candidates()):,} aesthetics have a colour link"],
        ["Can a calibration for aesthetics without training images help?", f"Not adopted: {SIDE['calibration']}"],
        ["Why do the trained graph methods fail on unseen aesthetics?",
         f"Only {n_aes['commons_train']} of the {len(candidates()):,} aesthetics have training images. {SIDE['unseen']}. The "
         "graph space carries little information about what an unseen aesthetic looks like"]] + probe_rows()))

    pc_path, ec_path = os.path.join(RESULTS, "arena_pairing_check.json"), os.path.join(RESULTS, "error_check", "summary.json")
    if os.path.exists(pc_path) or os.path.exists(ec_path):
        parts.append("<h3>Manual label checks (one author, 11 December 2026)</h3>")
    if os.path.exists(pc_path):
        with open(pc_path, encoding="utf-8") as f:
            pc = json.load(f)
        order = ["fits", "partly", "does not fit", "cannot tell"]
        parts.append(f"<p><b>Are.na pairings.</b> {pc['pairs']} image–aesthetic pairs from the LLM sample (2 per aesthetic; "
                     "image blocks only): does the image fit the aesthetic its channel was matched to? The share of each "
                     "answer, and each method's mean reciprocal rank of the pair's aesthetic by answer.</p>")
        rr_ = pc["reciprocal_rank"]
        parts.append(table(["", *[f"{a} ({pc['answers'].get(a, 0)})" for a in order]],
                           [["Share of pairs", *[f"{pc['share'].get(a, 0):.0%}" for a in order]]] +
                           [[m, *[f"{v[a]['mean']:.3f}" if a in v else "—" for a in order]] for m, v in rr_.items()],
                           width=False))
    if os.path.exists(ec_path):
        with open(ec_path, encoding="utf-8") as f:
            ec = json.load(f)
        cats = [("Recorded fits, M4's answer fits too", ("recorded yes / M4 yes",)),
                ("Recorded fits, M4's answer partly", ("recorded yes / M4 partly",)),
                ("Both partly", ("recorded partly / M4 partly",)),
                ("Label wrong or partly, M4 right", ("recorded no / M4 yes", "recorded partly / M4 yes",
                                                      "recorded no / M4 partly")),
                ("Real M4 error (recorded fits or partly, M4 does not)", ("recorded yes / M4 no", "recorded partly / M4 no")),
                ("Neither fits", ("recorded no / M4 no",))]
        parts.append("<p><b>Apparent false positives.</b> 30 Commons and 30 Are.na test images where M4's first answer is "
                     "not a recorded aesthetic (one per recorded aesthetic): does the recorded aesthetic fit the image, and "
                     "does M4's answer? Images too obscure to judge were skipped.</p>")
        parts.append(table(["", *ec.keys()],
                           [[name, *[str(sum(ec[s_]["cross"].get(k, 0) for k in keys)) for s_ in ec]] for name, keys in cats] +
                           [["Judged on both questions (skipped)",
                             *[f"{ec[s_]['both_answered']} ({ec[s_]['images'] - ec[s_]['both_answered']})" for s_ in ec]]],
                           width=False))

    with open(os.path.join(RESULTS, "quality_check", "auto_checks.json"), encoding="utf-8") as f:
        auto = json.load(f)
    with open(os.path.join(DATA, "music", "wiki_sound_check.csv"), encoding="utf-8") as f:
        s0 = [r["right"] for r in csv.DictReader(f)]
    ab = auto["ablation"]
    share = auto["retrieval_share_of_cosine_explained_by_top_5_shared_aesthetics"]
    prof = [v for k, v in share.items() if "pair" not in k]
    pair = [v for k, v in share.items() if "pair" in k]
    linked = auto["M1_cited_features_linked_to_the_aesthetic"]
    parts.append("<h2>9. Evidence and explanations</h2>")
    parts.append(table(["Check", "Result"], [
        ["S0 wiki sound links, 100 checked by hand",
         f"{s0.count('yes')} correct, {s0.count('no')} wrong, {s0.count('unsure')} undecided"],
        ["S0 cited concepts linked to the predicted aesthetic",
         f"{auto['S0_cited_concepts']['linked_to_the_aesthetic']:.0%}; their contribution agrees with the song's own values in "
         f"{auto['S0_cited_concepts']['contribution_matches_the_song_values']:.0%} of cases"],
        ["M1 cited motifs directly linked to the predicted aesthetic",
         f"{linked['all']:.0%} (object detector {linked.get('owlv2', 0):.0%}, CLIP {linked.get('clip', 0):.0%})"],
        ["Removing M1's cited motifs", f"The predicted aesthetic falls from rank 1 to a median rank of "
         f"{ab['M1 | all cited']['median_rank_after']:g}; removing an uncited motif: median rank "
         f"{ab['M1 | one not cited']['median_rank_after']:g}"],
        ["Removing S0's cited concepts", f"Rank 1 → median rank {ab['S0 | all cited']['median_rank_after']:g}; removing an "
         f"uncited concept: median rank {ab['S0 | one not cited']['median_rank_after']:g}"],
        ["Retrieval: share of a match explained by the 5 most shared aesthetics",
         f"Projection profiles {min(prof):.0%}–{max(prof):.0%}; pair-classifier profiles {min(pair):.0%}–{max(pair):.0%}"],    ] + ([[f"Manual check ({r['checked']} answers): {r['method'].replace('gemini', 'Gemini').replace('gemma', 'Gemma')}, "
             f"{r['evidence'].replace('owlv2', 'object detector')}",
             f"{float(r['share_yes']):.0%} correct, {float(r['share_yes_or_partly']):.0%} correct or partly"] for r in qc]
         or [["Manual check of M1's evidence and of the LLM explanations", "Pending"]])
         + ([["Manual check of the LLM explanations for songs", "Not done (too hard to judge from descriptor values)"]] if qc else [])))

    h = lambda m: f3(val(m, "commons_test", "held_out"))
    a = lambda m, sub="all": f3(val(m, "arena_test", sub))
    la = lambda m: f3(val(m, "arena_test", "all (llm items)"))
    llm_a = (f"On the LLM sample ({n_items('M2', 'arena_test', 'all (llm items)'):,} images) the LLMs lead clearly: Gemini "
             f"{la('llm_gemini')}, Gemma {la('llm_gemma')}, against M4 {la('M4')}." if val("llm_gemini", "arena_test", "all (llm items)")
             else "")
    gains, flips = [], []
    for s_, groups in (("commons_test", IMAGE_GROUPS), ("songs_test", SONG_GROUPS), ("arena_test", IMAGE_GROUPS)):
        ms = [k for _, methods in groups for k, *_ in methods if val(k, s_) is not None and val(k, s_, met="mrr_sub") is not None]
        gains += [val(k, s_, met="mrr_sub") - val(k, s_) for k in ms]
        flips += [abs(val(x, s_) - val(y, s_)) for x in ms for y in ms
                  if val(x, s_) > val(y, s_) and val(x, s_, met="mrr_sub") < val(y, s_, met="mrr_sub")]
    relaxed_li = (f"""<li><b>Relaxed scores:</b> counting a direct parent or subgenre of a recorded aesthetic as correct
raises every method's MRR by {min(gains):.3f}–{max(gains):.3f}; """ + (f"""the order of the methods changes only where
their strict MRR differs by less than {max(flips) + 0.0005:.3f}.""" if flips else "the order of the methods does not change.") +
                  " The misses are mostly not parents or subgenres of the recorded aesthetic.</li>") if gains else ""
    arena_li = f"""<li><b>Are.na (moodboard images, nothing trained or chosen there):</b> every method drops; M4 is the best
non-LLM method (MRR {a('M4')}), ahead of CLIP with the graph ({a('clip_graph')}) and the linear classifier ({a('linear')}).
The linear classifier is still best on the aesthetics with Commons training images ({a('linear', 'seen')} against {a('M4', 'seen')}
for M4) but near 0 on the aesthetics absent from Commons training ({a('linear', 'unseen')}; {n_items('M2', 'arena_test', 'unseen'):,}
images carry one), where M4 keeps {a('M4', 'unseen')}. The projections without CLIP fall most (M2 {t('M2')} on Commons,
{a('M2')} on Are.na). In retrieval the linear-classifier profiles lead again (songs → images nDCG@10
{mean('linear_profiles | songs->arena_test', 'ndcg@10'):.3f}), and the graph routes no longer beat their text counterparts.
{llm_a}</li>""" \
        if arena else ""
    parts.append(f"""<h2>10. Findings so far</h2><ol>
<li><b>Images:</b> Gemini is the strongest method (MRR {t('llm_gemini')}, {h('llm_gemini')} on held-out aesthetics), also on
the images it did not choose. Among the other methods, the linear classifier (a baseline) is best on seen aesthetics
(MRR {t('linear')}) but cannot rank aesthetics without training images; <b>M4 (CLIP + graph)</b> matches Gemma overall
(MRR {t('M4')} against {t('llm_gemma')}) and is the best non-LLM method that also works on held-out aesthetics ({h('M4')}).</li>
<li><b>Unseen aesthetics:</b> for images, only the CLIP-based methods and the LLMs work; for songs, every method is weak.</li>
{arena_li}
<li><b>Graph vs text, same conditions:</b> for songs, the graph projection beats the text projection (S2 {t('S2', 'songs_test')}
against S1 {t('S1', 'songs_test')}), and S3 adds the sound-concept links ({t('S3', 'songs_test')}); for images, the text
projection is ahead of M2 ({t('image_text_projection')} against {t('M2')}).</li>
<li><b>Retrieval (Commons):</b> the graph routes beat their text counterparts, the learned joint space and the LLM profiles on the label benchmark (the pilot ratings agreed);
but the linear-classifier profiles are the best there, as the benchmark rewards predicting the
recorded labels exactly. {human[1] if human else "The human ratings (two raters, two rounds) will show which matches people find compatible."}</li>
{relaxed_li}
{rag[1] if rag else ""}
<li><b>Pair classifiers:</b> they do not beat the projections overall, but give retrieval matches that are easier to explain.</li>
<li><b>LLMs on songs:</b> Gemini and Gemma reading descriptor values fall below the frequency baseline.</li>
<li><b>Evidence:</b> the graph-based evidence is faithful (removing it changes the prediction); S0's links are accurate; M1's
cited motifs are visible in most checked cases, and the LLMs' image explanations are almost always true.</li>
</ol></body></html>""")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
