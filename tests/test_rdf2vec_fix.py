"""Tests for the nearest-neighbour fix (diagnosis/rdf2vec_fix.py).

A toy KG reproduces the bug in seconds: aesthetics with relatedTo links and
nodes private to one aesthetic. The real-artifact test runs only if
diagnosis/artifacts/ exists (created by diagnosis/01_reproduce.ipynb).
"""
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "diagnosis"))

from rdf2vec_fix import entity_vectors  # noqa: E402

TOY_TTL = """
@prefix vibe: <https://w3id.org/vibe-ontology/> .
@prefix r: <https://w3id.org/aesthetics-kg/resource/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
r:aesthetic\\/gothic a vibe:Aesthetic ; rdfs:label "Gothic" ;
    vibe:relatedTo r:aesthetic\\/vampire , r:aesthetic\\/victorian ;
    vibe:hasArchitecturalStyle r:architecture\\/gothic ; vibe:hasMotif r:motif\\/skull , r:motif\\/candle .
r:aesthetic\\/vampire a vibe:Aesthetic ; rdfs:label "Vampire" ;
    vibe:relatedTo r:aesthetic\\/gothic ; vibe:hasMotif r:motif\\/skull , r:motif\\/bat .
r:aesthetic\\/victorian a vibe:Aesthetic ; rdfs:label "Victorian" ;
    vibe:relatedTo r:aesthetic\\/gothic ; vibe:hasMotif r:motif\\/candle , r:motif\\/lace .
r:aesthetic\\/cottagecore a vibe:Aesthetic ; rdfs:label "Cottagecore" ;
    vibe:relatedTo r:aesthetic\\/goblincore ; vibe:hasMotif r:motif\\/flower , r:motif\\/bread .
r:aesthetic\\/goblincore a vibe:Aesthetic ; rdfs:label "Goblincore" ;
    vibe:relatedTo r:aesthetic\\/cottagecore ; vibe:hasMotif r:motif\\/mushroom , r:motif\\/flower .
r:architecture\\/gothic rdfs:label "Gothic architecture" .
"""

TRAIN = textwrap.dedent("""
    import json, sys
    sys.path.insert(0, sys.argv[3])
    from seeded_walks import SeededRandomWalker
    from rdflib import Graph, RDF, Namespace, URIRef
    from pyrdf2vec import RDF2VecTransformer
    from pyrdf2vec.embedders import Word2Vec
    from pyrdf2vec.graphs import KG

    def main(ttl, n_jobs):
        g = Graph(); g.parse(ttl, format="turtle")
        vibe = Namespace("https://w3id.org/vibe-ontology/")
        entities = [str(s) for s in g.subjects(RDF.type, vibe.Aesthetic) if isinstance(s, URIRef)]
        transformer = RDF2VecTransformer(
            Word2Vec(epochs=20, vector_size=16, workers=1, seed=42),
            walkers=[SeededRandomWalker(4, 50, seed=42, n_jobs=n_jobs)], verbose=0)
        result = transformer.fit_transform(KG(ttl), entities)
        wv = transformer.embedder._model.wv
        print(json.dumps({"result_type": type(result).__name__, "result_len": len(result),
                          "entities": entities, "embeddings": [list(map(float, v)) for v in result[0]],
                          "vocab": list(wv.index_to_key),
                          "vocab_vectors": [list(map(float, wv[t])) for t in wv.index_to_key]}))

    if __name__ == "__main__":
        main(sys.argv[1], int(sys.argv[2]))
""")


def train_toy(tmp_path, n_jobs=1, hashseed="0"):
    ttl = tmp_path / "toy.ttl"
    ttl.write_text(TOY_TTL)
    script = tmp_path / "train_toy.py"
    script.write_text(TRAIN)
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    out = subprocess.run([sys.executable, str(script), str(ttl), str(n_jobs), os.path.join(ROOT, "diagnosis")],
                         capture_output=True, text=True, env=env, check=True, cwd=tmp_path)
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return train_toy(tmp_path_factory.mktemp("toy"))


def full_vocab_kv(toy):
    return entity_vectors(toy["vocab"], toy["vocab_vectors"])


def test_fit_transform_returns_embeddings_literals_tuple(toy):
    # The notebook's `embeddings = transformer.fit_transform(...)` is this pair.
    assert toy["result_type"] == "tuple" and toy["result_len"] == 2
    assert len(toy["entities"]) == 5
    assert len(toy["embeddings"]) == len(toy["entities"])


def test_bug_full_vocabulary_contains_non_entities(toy):
    entities = set(toy["entities"])
    foreign = [t for t in toy["vocab"] if t not in entities]
    assert any(t.startswith("b'") or t.startswith('b"') for t in foreign), "expected MD5-hashed walk tokens"
    query = toy["entities"][0]
    nbrs = full_vocab_kv(toy).most_similar(query, topn=len(toy["vocab"]) - 1)
    assert any(t not in entities for t, _ in nbrs)


def test_fix_returns_only_other_entities_without_duplicates(toy):
    kv = entity_vectors(toy["entities"], toy["embeddings"])
    for query in toy["entities"]:
        nbrs = kv.most_similar(query, topn=len(toy["entities"]) - 1)
        names = [t for t, _ in nbrs]
        assert set(names) == set(toy["entities"]) - {query}
        assert len(names) == len(set(names))


def test_fix_scores_equal_manual_cosine(toy):
    entities, E = toy["entities"], np.asarray(toy["embeddings"], dtype=np.float32)
    kv = entity_vectors(entities, E)
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    for i, query in enumerate(entities):
        for name, score in kv.most_similar(query, topn=len(entities) - 1):
            assert score == pytest.approx(float(En[i] @ En[entities.index(name)]), abs=1e-5)


def test_fix_vectors_are_the_entity_vectors_not_hashed_twins(toy):
    vocab = dict(zip(toy["vocab"], toy["vocab_vectors"]))
    kv = entity_vectors(toy["entities"], toy["embeddings"])
    for e in toy["entities"]:
        assert np.allclose(kv[e], vocab[e])


def test_entity_vectors_rejects_misaligned_input():
    with pytest.raises(ValueError):
        entity_vectors(["a", "b"], np.zeros((3, 4)))
    with pytest.raises(ValueError):
        entity_vectors(["a", "a"], np.zeros((2, 4)))


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_seeded_training_is_reproducible_across_processes(tmp_path, n_jobs):
    a = train_toy(tmp_path, n_jobs=n_jobs, hashseed="0")
    b = train_toy(tmp_path, n_jobs=n_jobs, hashseed="0")
    assert a["entities"] == b["entities"]
    assert np.allclose(a["embeddings"], b["embeddings"])


def star_kg():
    """root -> 20 hubs -> 20 leaves each."""
    from pyrdf2vec.graphs import KG, Vertex
    kg = KG()
    root = Vertex("root")
    for i in range(20):
        hub = Vertex(f"hub{i}")
        kg.add_walk(root, Vertex("p", predicate=True, vprev=root, vnext=hub), hub)
        for j in range(20):
            leaf = Vertex(f"leaf{i}_{j}")
            kg.add_walk(hub, Vertex("q", predicate=True, vprev=hub, vnext=leaf), leaf)
    return kg, root


def first_hop_count(walker):
    kg, root = star_kg()
    walks = walker._extract(kg, root)["root"]
    return len({w[2] for w in walks})


def test_pyrdf2vec_random_state_collapses_walks():
    # Documents the upstream bug: a fixed random_state re-seeds every hop.
    from pyrdf2vec.walkers import RandomWalker
    assert first_hop_count(RandomWalker(2, 20, n_jobs=1, random_state=42, md5_bytes=None)) <= 2


def test_seeded_walker_keeps_walks_random_and_reproducible():
    from seeded_walks import SeededRandomWalker
    a = first_hop_count(SeededRandomWalker(2, 20, seed=42, n_jobs=1, md5_bytes=None))
    assert a >= 8  # 10 tries: unseeded RandomWalker 12-15 of 20 hubs, this walker 11-16, random_state 1
    kg, root = star_kg()
    w1 = SeededRandomWalker(2, 20, seed=42, n_jobs=1)._extract(kg, root)
    w2 = SeededRandomWalker(2, 20, seed=42, n_jobs=1)._extract(kg, root)
    w3 = SeededRandomWalker(2, 20, seed=7, n_jobs=1)._extract(kg, root)
    assert sorted(w1["root"]) == sorted(w2["root"]) and sorted(w1["root"]) != sorted(w3["root"])


ART = os.path.join(ROOT, "diagnosis", "artifacts")


@pytest.mark.skipif(not os.path.exists(os.path.join(ART, "entities.json")), reason="run 01_reproduce.ipynb first")
def test_fix_on_real_artifacts():
    entities = json.load(open(os.path.join(ART, "entities.json")))
    kv = entity_vectors(entities, np.load(os.path.join(ART, "entity_embeddings.npy")))
    entity_set = set(entities)
    for query in entities:
        names = [t for t, _ in kv.most_similar(query, topn=10)]
        assert query not in names and len(set(names)) == 10 and set(names) <= entity_set


def test_shuffled_word2vec_trains_on_a_seeded_shuffle():
    """pyrdf2vec trains on walks grouped by entity; ShuffledWord2Vec interleaves them, reproducibly."""
    from seeded_walks import ShuffledWord2Vec

    class Capture:
        epochs, corpus_count = 1, 0

        def build_vocab(self, corpus, update=False):
            pass

        def train(self, corpus, total_examples, epochs):
            self.corpus = list(corpus)

    walks = [[(f"e{e}", f"w{i}") for i in range(50)] for e in range(4)]
    corpora = []
    for _ in range(2):
        w2v = ShuffledWord2Vec(seed=3)
        w2v._model = Capture()
        w2v.fit(walks)
        corpora.append(w2v._model.corpus)
    grouped = [w for entity_walks in walks for w in entity_walks]
    assert corpora[0] == corpora[1] != grouped
    assert sorted(corpora[0]) == sorted(grouped)
    assert len({w[0] for w in corpora[0][:50]}) == 4
