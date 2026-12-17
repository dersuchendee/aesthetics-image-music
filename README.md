# Graph-Based Aesthetic Prediction and Cross-Modal Retrieval for Images and Music

Code, shareable data and results accompanying the paper of the same title (under review). The repository is
anonymised for review.

The paper asks whether a knowledge graph of Internet aesthetics helps to predict the aesthetics of images and songs,
and to retrieve images and music that people judge to belong to the same aesthetic. It compares graph-based methods
with matched text-based counterparts, supervised and zero-shot baselines and two LLMs, and tests the LLMs with the
graph's knowledge as retrieved context (graph-RAG and text-RAG).

## Contents

| Path | What |
|---|---|
| `graph/` | Cleaning and extension of the Aesthetics Knowledge Graph (`clean_kg.py`): colours, visible motifs, music. Draft ontology terms (`vibe_*.draft.ttl`) and the colour and motif decisions (`COLOURS.md`, `MOTIFS.md`) |
| `music/` | Music layer: songs and artists from the wiki, MusicBrainz identification, AcousticBrainz descriptors (`build_ab_features.py`), the 26 sound concepts (`sound_mapping.csv`) and their links to aesthetics extracted with an LLM (`llm_sound.py`, verified quotes only) |
| `pool/` | The Commons image pool: categories and Wikidata images (`build_pool.py`), the LLM-assisted search and selection (`gemini_select.py`), hand-check sheets |
| `arena/collect.py` | Are.na collector: public channels only, rate-limited, user ids pseudonymised |
| `splits/` | Training, validation and test splits (images by uploader and near-duplicate groups, songs by artist groups, 15 held-out aesthetics) and the experimental graph without validation and test songs |
| `rdf2vec/` | The RDF2Vec notebook (outputs cleared), the three-seed run (`run_seeds.sh`), ComplEx (`kge_complex.py`) and the vectors used in the paper (`vectors_motif_matches/`) |
| `diagnosis/seeded_walks.py` | Seeded random walks for reproducible RDF2Vec embeddings |
| `pipeline/` | All methods and evaluations: features, matching (M0, M1, S0), projections and pair classifiers (M2, S2, S1 and text counterparts), fusion (M3, M4, S3), baselines, retrieval, LLM baselines and RAG (`llm_baseline.py`, `graphrag_compare.py`), evaluation (`evaluate.py`), human evaluation (`human_eval.py`), evidence checks (`quality_check.py`), content filter (`content_filter.py`), interactive map (`embedding_map.py`). `run_methods.sh` runs the methods in order |
| `pipeline/results/` | The results the paper reports and defers to the supplementary material: all prediction metrics with confidence intervals (`prediction_metrics.csv`, `per_aesthetic.csv`), retrieval (`retrieval__seed*.json`, top-10 lists for Commons and songs), weights chosen on validation (`selection_*.json`), the graph ablation of M4, the RAG comparison (`graphrag_comparison.json`), the evidence checks (`quality_check/`) and the human evaluation (`human_eval/`: pairs, anonymous individual ratings without comments, summaries, paired differences, agreement) |
| `analysis/` | Cost and timing estimates for the LLM runs and the local methods, and the check of correct predictions outside the RAG shortlist |
| `interface/` | The rating pages used in the human evaluation (main and second round) |
| `data/splits/` | Item ids, labels and splits for Commons images, songs and Are.na images |
| `data/kg/experimental/` | The experimental graph used for the embeddings (Turtle) |
| `data/music/` | AcousticBrainz descriptors of the 1,956 songs (`ab_features.csv`), the extracted sound links and their hand check |
| `data/pool/` | Commons image manifests with source page, licence and credit for every image; the content-check decisions; the excluded aesthetics |
| `data/arena/`, `data/features/` | Are.na channel–aesthetic mapping (channel ids only) and the content-filter flags (ids and scores, no text) |
| `data/llm/` | Every LLM answer (rankings, explanations, token counts) for the baselines and the RAG conditions |
| `tests/` | Unit tests (`python -m pytest tests`) |

## Not included

- **Images.** Commons images are not redistributed: `data/pool/manifest*.csv` lists each file's source page,
  licence and author, and the pipeline expects the thumbnails in `data/pool/images/`. Are.na images were processed
  with the platform's permission without being stored and are not shared; only block and channel ids and labels are.
- **Score files and image features** (several GB); they are recomputed by the pipeline.
- **Personal data.** Are.na user ids are not included; rater comments are removed.

## Setup

Python 3.11. pyRDF2Vec 0.2.3 pins old packages, so install it without dependencies:

```sh
python3.11 -m venv .venv
.venv/bin/pip install --no-deps pyrdf2vec==0.2.3
.venv/bin/pip install gensim rdflib attrs "cachetools<5" tqdm nest-asyncio aiohttp scikit-learn tomlkit pandas \
    networkx matplotlib jupyter nbconvert ipykernel pytest torch torchvision open_clip_torch transformers pillow \
    imagehash umap-learn
```

The LLM steps read their keys from the environment (`GEMINI_API_KEY`, `OPENAI_API_KEY`; Vertex AI uses the gcloud
login and `GOOGLE_CLOUD_PROJECT`). The Are.na collector needs `ARENA_TOKEN` and a contact in `ARENA_CONTACT`.
Check each provider's terms before running anything that sends data to it.

## Reproducing the results

1. `graph/clean_kg.py`, then `splits/split_images.py`, `splits/split_songs.py`, `splits/sound_links.py` and
   `splits/experimental_graph.py`.
2. `rdf2vec/run_seeds.sh` (seeds 1 to 3; `MATCHES=1` adds the checked motif links used in the paper).
3. `pipeline/image_features.py commons` (CLIP, palettes, motifs) and `pipeline/content_filter.py`.
4. `pipeline/run_methods.sh`, then `pipeline/evaluate.py`.
5. Optional, with API keys: `pipeline/llm_baseline.py` (baselines and `--variant graphrag,textrag`), then
   `pipeline/graphrag_compare.py`.

All weights and hyperparameters are chosen on the validation sets; every graph method runs with three seeds.

## Data sources and licences

The code is released under the MIT licence (`LICENSE`). The data keep the licences of their sources:

- Aesthetics Knowledge Graph and Aesthetics Wiki text: the wiki's text is CC BY-SA; quotes in
  `data/music/wiki_sound_links.csv` and descriptions in the graph keep that licence.
- Wikimedia Commons and Flickr images: each file's own licence, listed in the manifests (not redistributed here).
- MusicBrainz core data and AcousticBrainz descriptors: CC0.
- Are.na: ids and labels only, under the platform's permission for this research.
- LLM answers in `data/llm/`: generated with gemini-4-neon (Vertex AI) and Gemma 4 31B (Gemini API).
