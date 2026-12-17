"""Seeded random walks that are still random.

pyrdf2vec 0.2.3's Sampler.sample_hop builds `np.random.RandomState(self._random_state)`
at every hop (pyrdf2vec/samplers/sampler.py:173). With a seed, every hop draws the
same number, so an entity's walks collapse onto a few paths (gothic: 483 of 500
walks through one first hop). Without a seed each hop uses fresh OS entropy:
random, but not reproducible.

SeededRandomWalker keeps one generator per entity, seeded from (seed, entity), so
walks are random, reproducible and independent of n_jobs. Neighbour order comes
from Python sets, so also fix PYTHONHASHSEED.

ShuffledWord2Vec removes a second order effect: pyrdf2vec trains Word2Vec on
the walks in entity order, which makes entities trained together look similar.
"""
import zlib

import numpy as np
from pyrdf2vec.embedders import Word2Vec
from pyrdf2vec.samplers import UniformSampler
from pyrdf2vec.walkers import RandomWalker


class SeededUniformSampler(UniformSampler):
    def sample_hop(self, kg, walk, is_last_hop, is_reverse=False):
        # Sampler.sample_hop, drawing from self._rng instead of a new RandomState per hop
        subj = walk[0] if is_reverse else walk[-1]
        untagged_neighbors = [
            pred_obj
            for pred_obj in kg.get_hops(subj, is_reverse)
            if (pred_obj, len(walk)) not in self.visited
        ]
        if len(untagged_neighbors) == 0:
            if len(walk) > 2:
                pred_obj = (walk[1], walk[0]) if is_reverse else (walk[-2], walk[-1])
                self.visited.add((pred_obj, len(walk) - 2))
            return None
        rnd_id = self._rng.choice(
            range(len(untagged_neighbors)), p=self.get_weights(untagged_neighbors)
        )
        if is_last_hop:
            self.visited.add((untagged_neighbors[rnd_id], len(walk)))
        return untagged_neighbors[rnd_id]


class ShuffledWord2Vec(Word2Vec):
    """Word2Vec trained on a seeded shuffle of the walks.

    pyrdf2vec's Word2Vec.fit trains on the walks grouped by entity, in the order
    the entities were given, and gensim does not shuffle. The learning rate
    decays over the corpus, so entities trained next to each other drift
    together: on the aesthetics KG, top-10 neighbours are ~250 list positions
    apart in the training order but ~310 in another order (random: 347), and
    reordering the same entities changes neighbours more than a new seed does.
    """

    def fit(self, walks, is_update=False):
        corpus = [walk for entity_walks in walks for walk in entity_walks]
        np.random.RandomState(self.kwargs.get("seed", 1)).shuffle(corpus)
        self._model.build_vocab(corpus, update=is_update)
        self._model.train(corpus, total_examples=self._model.corpus_count, epochs=self._model.epochs)
        return self


class SeededRandomWalker(RandomWalker):
    def __init__(self, max_depth, max_walks, seed, **kwargs):
        super().__init__(max_depth, max_walks, sampler=SeededUniformSampler(), **kwargs)
        self.seed = seed

    def _extract(self, kg, entity):
        self.sampler._rng = np.random.RandomState([self.seed, zlib.crc32(entity.name.encode())])
        return super()._extract(kg, entity)
