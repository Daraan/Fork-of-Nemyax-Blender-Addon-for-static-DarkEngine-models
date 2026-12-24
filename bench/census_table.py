"""Table of the measure-only counters (core.md 7.3) from a bench run with `--param census=1`:

    cd bench && cargo run --release -- --strategies greedy,lookahead --param census=1 MODELS...
    python -I bench/census_table.py [bench/out/results.jsonl]

Per row: what each idea could have saved on the tree that was built, as a share of its cuts.
"""
import json
import os
import sys

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "results.jsonl")
rows = [json.loads(line) for line in open(path, encoding="utf-8")]
rows = [r for r in rows if r["internal"] and "census" in r["internal"]]


def share(part, cuts):
    return f"{part} ({100 * part // cuts} %)" if cuts else str(part)


print("| model | strategy | cuts | bound old | bound cover | stays whole, strict | stays whole, loose | nodes with several groups | cuts in another group "
      "| offset planes: untouching cuts saved | 13 directions: untouching cuts saved | offset planes: nodes with a zero-cut plane | cutting nodes |")
print("|" + "---|" * 13)
for r in rows:
    i, c = r["internal"], r["internal"]["census"]
    cuts = c["cuts"]
    cover = str(c["cover_lower"]) if c["cover_lower"] == c["cover_upper"] else f'{c["cover_lower"]} to {c["cover_upper"]}'
    print(f'| {r["model"]} | {r["strategy"]} | {cuts} | {i["min_cuts"]} | {cover} | {share(c["whole_strict"], cuts)} | {share(c["whole_loose"], cuts)} '
          f'| {c["multi_group_nodes"]} | {c["cuts_other_group"]} | {share(c["offset"]["saved_untouching"], cuts)} | {share(c["fixed"]["saved_untouching"], cuts)} '
          f'| {c["offset"]["zero_nodes"]} | {c["cutting_nodes"]} |')

print()
print("| model | strategy | seconds: conflict graph | rest of node analysis | plane choice | partition |")
print("|---|---|---|---|---|---|")
for r in rows:
    print(f'| {r["model"]} | {r["strategy"]} | ' + " | ".join(f"{x:.3f}" for x in r["internal"]["census"]["seconds"]) + " |")

picked = [(r, r["internal"]["census"]["picks"]) for r in rows if r["internal"]["census"]["picks"]]
if picked:
    # columns of a row: faces, is greedy's pick, cut bytes, cuts, edges broken, imbalance, rollout cost, chosen
    print()
    print("| model | nodes rated | greedy's pick replaced | of those: more cut bytes at the node | more edges broken | better balance | rollout bytes saved |")
    print("|---|---|---|---|---|---|---|")
    for r, picks in picked:
        nodes, node = [], []
        for p in picks:
            if p[1] and node:
                nodes.append(node)
                node = []
            node.append(p)
        nodes.append(node)
        changed = [(next(p for p in n if p[1]), next(p for p in n if p[7])) for n in nodes if not next(p for p in n if p[7])[1]]
        more = lambda k: sum(c[k] > g[k] for g, c in changed)
        print(f'| {r["model"]} | {len(nodes)} | {len(changed)} | {more(2)} | {more(4)} | {sum(c[5] < g[5] for g, c in changed)} | {sum(g[6] - c[6] for g, c in changed)} |')
