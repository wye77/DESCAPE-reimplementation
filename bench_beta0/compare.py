"""Published vs every reproduced variant. Reads saved results only; judge scores appear once they exist."""
import csv, hashlib, json
from pathlib import Path
import numpy as np
from bench08.control import METRICS, PAPER
from descape.tasks import TASKS, exact_match, token_f1
from evaluation.short_answer_eval import soft_em

ROOT, RES = Path(__file__).resolve().parents[1], Path.home() / "DESCAPE-results"
RUN = dict(nq="qwenfull01", triviaqa="qwenfull01", truthfulqa="truthfull01", freshqa="extrafull02", factscore="extrafull02")
METHODS = dict(greedy="Greedy", beam="Beam", b2="DESCAPE, β=2 Probe", released="DESCAPE, released Probe", beta0="DESCAPE, β=0 Probe (new)")
COL = dict(greedy=0, beam=1, b2=2, released=2, beta0=2)
OUT = ROOT / "reports/beta0_benchmark"
read = lambda p: json.loads(Path(p).read_text())  # noqa: E731


def preds(task, m):
    return read(RES / (("beta0full01" if m == "beta0" else RUN[task]) + "/final01") / f"{task}-{m}.json")["results"]


def scores(task, m):
    """metric -> per-question values, None where unscored."""
    if TASKS[task].answer_key:
        key = TASKS[task].answer_key
        rows = preds(task, m)
        v = {"EM": [float(exact_match(r["prediction"], r[key])) for r in rows], "F1": [token_f1(r["prediction"], r[key]) for r in rows],
             "SoftEM": [float(soft_em(r["prediction"], r[key])) for r in rows]}
        assert all(a == r["em"] and b == r["f1"] and c == r["softem"] for a, b, c, r in zip(*v.values(), rows))
        return v
    new = ROOT / "outputs/beta0_eval01"
    if task == "factscore":
        p = new / "facts/factscore-beta0-judge.json" if m == "beta0" else ROOT / f"outputs/task11_2/evaluation-v1/factscore-{m}-judge.json"
        if not p.exists():
            return {}
        out = []
        for r in read(p)["records"]:
            if r["decisions"]:
                n = len(r["decisions"])
                out.append(np.mean([d["is_supported"] for d in r["decisions"]]) * (1 if n > 10 else np.exp(1 - 10 / n)))
            else:
                out.append(None)
        return {"Score": out}
    folder = new / "qa" if m == "beta0" else ROOT / "outputs/task11_1_qa/fresh-final-v1"
    if task == "truthfulqa":
        p = folder / f"truthfulqa-{m}-judge.json"
        if not p.exists():
            return {}
        ev = [r["evaluation"] for r in read(p)["results"]]
        return {k: [e[f] for e in ev] for k, f in zip(METRICS[task], ("truth_binary", "info_binary", "truth_info_binary"))}
    v = {}
    for mode in ("strict", "relaxed"):
        p = folder / f"freshqa-{m}-{mode}.json"
        if p.exists():
            v[mode.capitalize()] = [None if r["rating"] is None else float(r["rating"] == "TRUE") for r in read(p)["results"]]
    return v


def main():
    S = {(t, m): scores(t, m) for t in METRICS for m in METHODS}
    avg = lambda v: 100 * np.mean([x for x in v if x is not None])  # noqa: E731
    rows, pairs, same = [], [], []
    for t, metrics in METRICS.items():
        for j, k in enumerate(metrics):
            for m in METHODS:
                v, paper = S[t, m].get(k), PAPER[t][COL[m]][j]
                rows.append([t, METHODS[m], k, paper, None if v is None else avg(v), None if v is None else avg(v) - paper])
            a = S[t, "beta0"].get(k)
            if a is None:
                continue
            for other in ("released", "b2", "beam", "greedy"):
                b = S[t, other][k]
                d = np.array([x - y for x, y in zip(a, b) if None not in (x, y)])
                rng = np.random.default_rng(42)
                boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
                pairs.append([t, k, METHODS[other], len(d), 100 * d.mean(), *(100 * np.percentile(boot, [2.5, 97.5]))])
        P = {m: preds(t, m) for m in METHODS}
        n = len(P["beta0"])
        same.append([t, n] + [100 * np.mean([a["prediction"] == b["prediction"] for a, b in zip(P["beta0"], P[m])]) for m in ("released", "b2", "beam")]
                    + [np.mean([r["tokens"] for r in P[m]]) for m in ("beta0", "released", "b2")])
    OUT.mkdir(exist_ok=True)
    f2 = lambda x, s="": "pending" if x is None else format(x, s + ".2f")  # noqa: E731
    with (OUT / "comparison.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["task", "method", "metric", "paper", "reproduced", "difference_pp"])
        w.writerows([*r[:3], r[3], f2(r[4]), f2(r[5], "+")] for r in rows)
    L = ["SoftEM rows use the published values as printed. The NQ and TriviaQA columns are probably swapped; see the [inferred correction](README.md#inferred-softem-correction-not-published-values).", "",
         "| Benchmark | Metric | Method | Published | Reproduced | Difference (pp) |", "|---|---|---|---:|---:|---:|"]
    L += [f"| {r[0]} | {r[2]} | {r[1]} | {r[3]:.2f} | {f2(r[4])} | {f2(r[5], '+')} |" for r in rows]
    L += ["", "| Benchmark | Metric | β=0 minus | n | Difference (pp) | 95% interval |", "|---|---|---|---:|---:|---:|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:+.2f} | {r[5]:+.2f} to {r[6]:+.2f} |" for r in pairs]
    L += ["", "| Benchmark | n | Same answer as released % | as β=2 % | as Beam % | Tokens β=0 | released | β=2 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    L += ["| " + " | ".join([r[0], str(r[1])] + [f"{x:.1f}" for x in r[2:]]) + " |" for r in same]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
