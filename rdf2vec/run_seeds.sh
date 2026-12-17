#!/bin/zsh
# Final RDF2Vec run: the notebook once per seed (default 1, 2, 3; or the seeds given as arguments), with
# PYTHONHASHSEED fixed. SHUFFLE=1 (default) trains Word2Vec on the walks in a seeded random order; SHUFFLE=0
# keeps pyRDF2Vec's order. ENTITIES=aesthetics runs the ablation (walks only from aesthetics) -> vectors_aesthetics_only/.
# MATCHES=1 adds the hand-checked motif links (data/kg/motif_matches.ttl) -> vectors_motif_matches/; with MERGE=1 each
# group of "same" motifs becomes one node instead -> vectors_motif_matches_merged/.
cd "${0:A:h}"
seeds=("$@")
(( $#seeds )) || seeds=(1 2 3)
for seed in $seeds; do
  echo "$(date +%H:%M:%S) seed $seed"
  SEED=$seed SHUFFLE=${SHUFFLE:-1} ENTITIES=${ENTITIES:-all} MATCHES=${MATCHES:-0} MERGE=${MERGE:-0} PYTHONHASHSEED=0 ../.venv/bin/jupyter nbconvert --to notebook --execute \
    --ExecutePreprocessor.timeout=-1 --output "executed_${ENTITIES:+${ENTITIES}_}$([ "${MATCHES:-0}" = 1 ] && echo matches_)$([ "${MERGE:-0}" = 1 ] && echo merged_)seed$seed.ipynb" aesthetics_kg_rdf2vec.ipynb 2>&1 | grep -v -i warn
done
echo "$(date +%H:%M:%S) all done"
