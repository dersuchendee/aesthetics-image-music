"""Per-call time estimates from the answer timestamps (second resolution) in data/llm/*.jsonl (read only)."""
import json, os
from datetime import datetime, timedelta
import numpy as np
LLM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "llm")
PAUSE = 4.0

def load(name):
    with open(os.path.join(LLM, name), encoding="utf-8") as f:
        return [json.loads(l) for l in f]

def q(x):
    x = np.array(x, dtype=float)
    return f"n={len(x)}, median {np.median(x):.1f} s, IQR {np.percentile(x, 25):.1f}-{np.percentile(x, 75):.1f} s"

# 1. Baseline runs: one model per process, one stream, PAUSE s between items -> interval - PAUSE = image prep + call
for s in ("commons_test", "arena_test"):
    for m in ("gemini", "gemma"):
        R = load(f"{m}__{s}.jsonl")
        t = sorted(datetime.fromisoformat(r["time"]) for r in R)
        d = np.diff([x.timestamp() for x in t])
        span = (t[-1] - t[0]).total_seconds()
        print(f"baseline {m} {s}: wall {span / 3600:.1f} h for {len(R)} answers ({span / len(R):.1f} s per answer); "
              f"interval {q(d)}; interval - pause, median {np.median(d) - PAUSE:.1f} s; gaps > 10 min: {(d > 600).sum()}")

# 2. RAG runs: per item one stream writes gemini_graphrag (t1), gemma_graphrag (t2), gemini_textrag (t3), gemma_textrag (t4)
for s in ("commons_test", "arena_test"):
    T = {k: {r["id"]: datetime.fromisoformat(r["time"]) for r in load(f"{k}__{s}.jsonl")}
         for k in ("gemini_graphrag", "gemma_graphrag", "gemini_textrag", "gemma_textrag")}
    ids = sorted(set.intersection(*(set(v) for v in T.values())), key=lambda i: T["gemini_graphrag"][i])
    g_text = [(T["gemini_textrag"][i] - T["gemma_graphrag"][i]).total_seconds() for i in ids]
    print(f"RAG {s}: {len(ids)} items; Gemini text-RAG call (t3 - t2): {q(g_text)}")
    m_graph = [(T["gemma_graphrag"][i] - T["gemini_graphrag"][i]).total_seconds() for i in ids]
    m_text = [(T["gemma_textrag"][i] - T["gemini_textrag"][i]).total_seconds() for i in ids]
    print(f"   Gemma graph-RAG (t2 - t1, includes the 20 s pacing wait across streams): {q(m_graph)}")
    print(f"   Gemma text-RAG (t4 - t3, same): {q(m_text)}")
    per_item = [(T["gemma_textrag"][i] - T["gemini_graphrag"][i]).total_seconds() for i in ids]
    print(f"   t4 - t1 (three of the four calls of an item): {q(per_item)}")
    if s == "commons_test":  # the first items ran in one stream (14 Dec, before the sharded run at ~20:50)
        cut = datetime(2026, 12, 14, 20, 45)
        one = [i for i in ids if T["gemma_textrag"][i] < cut]
        prev = None
        g_graph, m_g, m_t = [], [], []
        for i in one:
            if prev is not None:
                g_graph.append((T["gemini_graphrag"][i] - T["gemma_textrag"][prev]).total_seconds() - PAUSE)
            m_g.append((T["gemma_graphrag"][i] - T["gemini_graphrag"][i]).total_seconds())
            m_t.append((T["gemma_textrag"][i] - T["gemini_textrag"][i]).total_seconds())
            prev = i
        print(f"   single-stream part ({len(one)} items): Gemini graph-RAG (t1 - previous t4 - pause) {q(g_graph)}")
        print(f"   single-stream part: Gemma graph-RAG (t2 - t1) {q(m_g)}; Gemma text-RAG (t4 - t3) {q(m_t)}")
