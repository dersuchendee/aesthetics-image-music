"""Were the right overrides (first answer outside the shortlist, and right) named in the shortlist's graph facts or wiki text?"""
import sys
sys.path.insert(0, ".")
from common import candidates, held_out_aesthetics, items_of
from graphrag_compare import answers
from llm_baseline import descriptions, graph_facts, labels, shortlists
item_set = sys.argv[1]
cand, names, held = candidates(), labels(), held_out_aesthetics()
short = shortlists(item_set, names)
facts = graph_facts(names)
desc = descriptions()
items = {it["id"]: it for it in items_of(item_set)}
mod = next(iter(next(iter(facts.values()))))  if False else None
for model in ("gemini", "gemma"):
    for variant in ("graphrag", "textrag"):
        got = answers(model, variant, item_set)
        n = in_facts = in_text = n_held = 0
        for i, m in got.items():
            if not m or cand.index(m[0]) in short[i] or m[0] not in items[i]["labels"]:
                continue
            n += 1
            n_held += m[0] in held
            name = names[cand.index(m[0])].lower()
            sl = [cand[j] for j in short[i]]
            in_facts += any(name in " ".join(facts[a].values()).lower() for a in sl)
            in_text += any(name in desc[a][:400].lower() for a in sl)
        print(f"{model} {variant}: {n} right overrides ({n_held} held-out); gold named in graph facts {in_facts}, in wiki text {in_text}")
