"""Cost and timing statistics of the LLM image runs, from data/llm/*.jsonl (read only)."""
import json, os, sys
from collections import Counter, defaultdict
from datetime import datetime
import numpy as np
LLM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "llm")

def rows(name):
    with open(os.path.join(LLM, name), encoding="utf-8") as f:
        return [json.loads(l) for l in f]

def tok(r):
    u = r.get("usage", {})
    return u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0), u.get("thoughtsTokenCount", 0)

out = {}
for s in ("commons_test", "arena_test", "commons_val"):
    for m in ("gemini", "gemma"):
        for v in ("", "_graphrag", "_textrag"):
            name = f"{m}{v}__{s}.jsonl"
            if not os.path.exists(os.path.join(LLM, name)):
                continue
            R = rows(name)
            final = R[-1]["prompt_version"]
            F = [r for r in R if r["prompt_version"] == final]
            other = [r for r in R if r["prompt_version"] != final]
            st = Counter(r["status"] for r in F)
            scored = sum(r["status"] == "ok" and bool(r.get("matched")) for r in F)
            T = np.array([tok(r) for r in F])
            img = [next((d["tokenCount"] for d in r.get("usage", {}).get("promptTokensDetails", []) if d["modality"] == "IMAGE"), 0) for r in F]
            dollars = sum(r["dollars"] for r in F)
            times = sorted(datetime.fromisoformat(r["time"]) for r in F)
            key = f"{m}{v or '_baseline'} {s}"
            out[key] = {"calls": len(F), "status": dict(st), "scored": scored, "ids_unique": len({r['id'] for r in F}),
                        "logged_dollars": round(dollars, 2), "per_1000_scored": round(1000 * dollars / max(scored, 1), 2),
                        "median_tokens_in_out_think": [int(x) for x in np.median(T, 0)], "mean_tokens_in_out_think": [int(x) for x in T.mean(0)],
                        "median_image_tokens": int(np.median(img)),
                        "first": str(times[0]), "last": str(times[-1]),
                        "other_versions": {"calls": len(other), "dollars": round(sum(r['dollars'] for r in other), 2),
                                           "versions": dict(Counter(r['prompt_version'] for r in other))},
                        "models": dict(Counter(r.get("model_version") or r.get("model") for r in F))}
json.dump(out, sys.stdout, indent=1, default=str)
