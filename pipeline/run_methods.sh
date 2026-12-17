#!/bin/zsh
# Every method and the evaluation on the real data (data/), once the features exist: the RDF2Vec seeds given as
# arguments (default 1 2 3). Are.na is included once its feature pass is complete (common.arena_ready); rerun this
# script then. Ends with the automatic quality checks (first seed). The LLM scores are written by llm_baseline.py and
# picked up by evaluate.py whenever it runs.
# Usage: ./run_methods.sh [SEED ...]
set -e
cd "${0:A:h}"
export HF_HUB_OFFLINE=1
PY=../.venv/bin/python
seeds=("$@")
(( $#seeds )) || seeds=(1 2 3)
step() { echo "\n== $(date +%H:%M:%S) $*"; "$@"; }
step $PY projection.py images text
step $PY projection.py songs text
step $PY music_graph.py
step $PY baselines.py songs
step $PY pair_classifier.py images text
step $PY pair_classifier.py songs text
for s in $seeds; do
  step $PY projection.py images rdf2vec $s
  step $PY projection.py songs rdf2vec $s
  step $PY pair_classifier.py images rdf2vec $s
  step $PY pair_classifier.py songs rdf2vec $s
  step $PY image_graph.py $s
  step $PY music_graph.py $s
  step $PY baselines.py images $s
  step $PY fusion.py $s
  step $PY joint_space.py $s
  step $PY retrieval.py $s
  if [ -f ../rdf2vec/vectors_aesthetics_only_motif_matches/seed$s.npy ]; then
    step $PY projection.py images rdf2vec_aesthetics_only $s
    step $PY projection.py songs rdf2vec_aesthetics_only $s
  fi
done
step $PY evaluate.py
step $PY quality_check.py auto $seeds[1]
echo "\n== $(date +%H:%M:%S) methods done"
