"""Compute the Configuration Tax from a run file.

CT(point) = 1 - mean(default throughput) / mean(confirmed tuned throughput)
Headline  = median CT across the workload points, with two 95% bootstrap
            intervals (10,000 draws each): one resamples repetitions within each
            point (measurement noise), one resamples points as well (dependence
            on the chosen workload grid).
Throughput is output tokens per second. The same is reported for SLO goodput.
"""
import json, random, statistics, sys
from collections import defaultdict


def load(path):
    d = defaultdict(lambda: {"default": [], "confirm": []})
    for line in open(path):
        r = json.loads(line)
        if r["phase"] in ("default", "confirm"):
            d[r["point_id"]][r["phase"]].append(r)
    return d


def tax(d, metric, draws=10000, seed=0, resample_points=False):
    pts = sorted(p for p in d if d[p]["default"] and d[p]["confirm"])
    def ct(p, dv, tv):
        t = statistics.mean(tv)
        return 1 - statistics.mean(dv) / t if t > 0 else float("nan")
    per = {p: ct(p, [r[metric] for r in d[p]["default"]], [r[metric] for r in d[p]["confirm"]]) for p in pts}
    med = statistics.median(per.values())
    rng = random.Random(seed)
    boots = []
    for _ in range(draws):
        vals = []
        for p in (rng.choices(pts, k=len(pts)) if resample_points else pts):
            dv = [rng.choice(d[p]["default"])[metric] for _ in d[p]["default"]]
            tv = [rng.choice(d[p]["confirm"])[metric] for _ in d[p]["confirm"]]
            vals.append(ct(p, dv, tv))
        boots.append(statistics.median(vals))
    raw = list(boots)
    boots.sort()
    tax.last_draws = raw  # unsorted bootstrap medians, for paired comparisons
    return per, med, (boots[int(0.025 * draws)], boots[int(0.975 * draws) - 1])


def main(path):
    d = load(path)
    for metric in ("output_throughput", "request_goodput"):
        per, med, ci = tax(d, metric)
        _, _, ci2 = tax(d, metric, resample_points=True)
        wins = sum(1 for p in d if d[p]["confirm"] and d[p]["confirm"][0]["config_id"] == "default")
        print(f"{metric}: median CT {med:.3f}  95% CI reps [{ci[0]:.3f}, {ci[1]:.3f}]  "
              f"reps+points [{ci2[0]:.3f}, {ci2[1]:.3f}]  points {len(per)}  default kept at {wins}")
    print("Verdicts against H3a/H3b are computed by compare.py across the two card files.")


if __name__ == "__main__":
    main(sys.argv[1])
