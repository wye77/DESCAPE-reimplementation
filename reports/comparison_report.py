"""Build reports/DESCAPE_comparison.html and .pdf. Every reproduced number is computed from saved outputs. No API or GPU.

python -B -m reports.comparison_report

Set CHROME to the Chrome or Chromium program if it is not in the default macOS location.
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.stats import spearmanr

from bench08.control import METRICS, PAPER
from bench_beta0.compare import scores

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "reports"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
DATE = "1 January 2027"
PAGES = 4
METHODS = [("greedy", 0, "Greedy"), ("beam", 1, "Beam Search"), ("b2", 2, "DESCAPE*<br>(Grouped β = 2)"),
           ("released", 2, "DESCAPE*<br>(Released)"), ("beta0", 2, "DESCAPE*<br>(Official β = 0)")]
NAMES = dict(nq=("NQ", "3,610"), triviaqa=("TriviaQA", "3,000"), truthfulqa=("TruthfulQA", "817"), freshqa=("FreshQA", "600"), factscore=("FActScore", "499"))
STYLE = """<style>
@page{size:A4 landscape;margin:0}
body{margin:0;background:#eee;font:12pt/1.15 "Times New Roman",Times,serif;color:#111}
section{box-sizing:border-box;width:297mm;margin:6mm auto;background:white;padding:10mm 14mm;min-height:209mm}
@media print{section{margin:0;break-after:page}section:last-child{break-after:auto}body{background:white}}
header{display:flex;justify-content:space-between;font-size:10.5pt}
h1{font-size:17pt;margin:8pt 0 9pt;font-weight:normal}
table{width:100%;border-collapse:collapse;table-layout:fixed;border-block:1.6pt solid black}
thead{border-bottom:1pt solid}th{font-weight:normal;text-align:left}
thead th{padding:4pt 3pt}thead tr+tr th{text-align:center;border-top:.65pt solid;font-size:11.5pt}
th[colspan]{text-align:center;font-size:13pt}
tbody th,td{padding:1.45pt 3pt;vertical-align:top}
tbody tr:first-child>*{padding-top:7pt}
tbody tr:last-child>*{padding-bottom:3pt}
tbody:last-of-type tr:last-child>*{padding-bottom:7pt}
td{text-align:right;padding-right:calc(6px + 3.4%);font-variant-numeric:tabular-nums}
small{display:block;font-size:10.5pt;margin-top:2pt}
footer{margin-top:9pt;font-size:10.5pt;line-height:1.3}
p{margin:2pt 0}
.ref{text-align:center;font-size:13pt}
.text th{text-align:left!important}
.text{margin-bottom:12pt}
.notes p{margin:0 0 6pt;line-height:1.25}
</style>"""


def num(x, spec=".2f"):
    return format(x, spec).replace("-", "−")


def page(i, body):
    return (f'<section><header><span>DESCAPE reproduction results: Qwen2.5-7B-Instruct only</span><span>{DATE} &emsp; {i} / {PAGES}</span></header>\n{body}</section>')


def benchmark_table(tasks):
    cols = "".join(f'<col style="width:{w}%">' for w in (13, 10, 13, 11, 12, 14, 13, 14))
    out = [f'<table><colgroup>{cols}</colgroup>\n<thead><tr><th rowspan="2">Dataset</th><th rowspan="2">Metric</th><th rowspan="2">Source</th>'
           '<th colspan="5">Qwen2.5-7B-Instruct</th></tr>\n<tr>' + "".join(f"<th>{m[2]}</th>" for m in METHODS) + "</tr></thead>"]
    for t in tasks:
        per = {m: scores(t, m) for m, _, _ in METHODS}
        for j, k in enumerate(METRICS[t]):
            paper = [PAPER[t][c][j] for _, c, _ in METHODS]
            got = []
            for m, _, _ in METHODS:
                v = [x for x in per[m][k] if x is not None]
                assert len(v) == int(NAMES[t][1].replace(",", "")), (t, m, k, len(v))
                got.append(100 * np.mean(v))
            name = f"{NAMES[t][0]}<small><i>n</i> = {NAMES[t][1]}</small>" if j == 0 else ""
            out.append(f'<tbody><tr><th rowspan="3">{name}</th><th rowspan="3"><b>{k}</b></th><th>Paper</th>' + "".join(f"<td>{num(p)}</td>" for p in paper) + "</tr>\n"
                       "<tr><th>Reproduced</th>" + "".join(f"<td><b>{num(g)}</b></td>" for g in got) + "</tr>\n"
                       "<tr><th>Δ (pp)</th>" + "".join(f"<td>{num(g - p, '+.2f')}</td>" for g, p in zip(got, paper)) + "</tr></tbody>")
    return "\n".join(out) + "</table>"


def probe_rows():
    """(set, n, {probe: [rho, bias, MAE, risk %, bonus %]}). The common subset comes from beta0_clean.py's saved output."""
    z, old = (np.load(ROOT / f"outputs/{r}/validation.npz") for r in ("beta0_split01", "official_split01"))
    assert np.array_equal(z["target"], old["target"]) and np.array_equal(z["index"], old["index"])
    import torch
    n = 2073480
    held = np.zeros(n, bool)
    held[torch.randperm(n, generator=torch.Generator().manual_seed(42))[n - int(n * 0.2):].numpy()] = True
    q = held[z["index"]]
    y, full = z["target"][q].astype(float), {}
    for k, p in dict(beta2_official=old["official"], beta0=z["beta0"]).items():
        p = p[q].astype(float)
        d = p - y
        full[k] = [spearmanr(p, y)[0], d.mean(), abs(d).mean(), 100 * (p > 3).mean(), 100 * ((p >= .5) & (p < 3)).mean()]
    common, size = {}, 0
    for line in (HERE / "independent_audit/beta0_clean.txt").read_text().splitlines():
        if line.startswith("held out by beta0 and released "):
            k = line[34:].split()[0]
            v = dict(re.findall(r"([A-Za-z%]+)=([-+\d.]+)", line))
            common[k], size = [float(v[x]) for x in ("rho", "bias", "MAE", "risk%", "bonus%")], int(v["n"])
    return [("Full validation split", int(q.sum()), full), ("Common held-out subset", size, common)]


def probe_table():
    probes = [("beta2_official", "Official split<br>β = 2"), ("beta0", "Official split<br>β = 0"), ("released", "Released")]
    cols = "".join(f'<col style="width:{w}%">' for w in (22, 27, 17, 17, 17))
    out = [f'<table><colgroup>{cols}</colgroup>\n<thead><tr><th rowspan="2">Evaluation rows</th><th rowspan="2">Measure</th>'
           '<th colspan="2">Controlled pair</th><th class="ref">Reference</th></tr>\n<tr>' + "".join(f"<th>{p[1]}</th>" for p in probes) + "</tr></thead>"]
    labels = [("Spearman ρ", ".3f"), ("Mean bias", "+.2f"), ("Mean absolute error", ".2f"), ("Marked as risk (%)", ".1f"), ("Given bonus (%)", ".1f")]
    for name, n, v in probe_rows():
        rows = []
        for i, (label, spec) in enumerate(labels):
            head = f'<th rowspan="5">{name}<small><i>n</i> = {n:,}</small></th>' if i == 0 else ""
            cells = "".join(f"<td><b>{num(v[p][i], spec)}</b></td>" if p in v else "<td>n/a†</td>" for p, _ in probes)
            rows.append(f"<tr>{head}<th>{label}</th>{cells}</tr>")
        out.append("<tbody>" + "\n".join(rows) + "</tbody>")
    return "\n".join(out) + "</table>"


SCALE = "<p>Scores are percentages. Δ = Reproduced − Paper, in percentage points (pp). <i>n</i> is the number of scored examples per method.</p>\n"
STAR = ("<p>* The Probe variants share one published score per metric (<i>Look Before You Leap</i>, Tables 1 and 12). "
        "Grouped β = 2 and Official β = 0 also differ in training split (Table 4).</p>\n")


def swapped():
    """Reproduced minus published SoftEM after exchanging the paper's two SoftEM columns."""
    out = {}
    for m, c, _ in METHODS:
        out[m] = [100 * np.mean(scores(a, m)["SoftEM"]) - PAPER[b][c][2] for a, b in (("nq", "triviaqa"), ("triviaqa", "nq"))]
    return out


def build():
    s = swapped()
    near = [abs(x) for m in ("greedy", "beam", "released", "beta0") for x in s[m]]
    p1 = ('<h1><b>Table 1.</b> Short-answer accuracy on NQ and TriviaQA</h1>\n' + benchmark_table(["nq", "triviaqa"]) + "<footer>" + SCALE + STAR +
          "<p>Published SoftEM values are kept as printed, but the paper’s NQ and TriviaQA columns appear to be swapped: its TriviaQA SoftEM is below its EM, which is not "
          f"expected. Exchanging them leaves gaps of at most {max(near):.2f} pp, except for Grouped β = 2 ({num(s['b2'][0], '+.2f')} and {num(s['b2'][1], '+.2f')} pp). The authors have not confirmed this.</p></footer>")
    p2 = ('<h1><b>Table 2.</b> TruthfulQA, FreshQA and FActScore</h1>\n' + benchmark_table(["truthfulqa", "freshqa", "factscore"]) + "<footer>" + SCALE + STAR +
          "<p>T×I is the share of answers that pass both Truth and Info. All judge scores use gpt-4o-mini-2024-07-18. FActScore excludes one of 500 topics for every method.</p></footer>")
    p3 = ('<h1><b>Table 3.</b> Controlled Probe training experiment: effect of β on the same split</h1>\n' + probe_table() + "<footer>"
          "<p><b>This table measures Probe prediction quality, not benchmark accuracy.</b> The controlled pair used the same official trainer, data, candidate split, seed and "
          "initial random state. Only β was changed in the training configuration; thread count also differed, which can affect rounding. The benchmark comparison in Tables 1 and 2 is not controlled in this way.</p>\n"
          "<p>Bias and absolute error are in units of δ, the attribution signal. A candidate is marked as risk when its predicted δ exceeds 3, and given a bonus when it lies in [0.5, 3).</p>\n"
          "<p>† Omitted because about 80% of these rows were in the released Probe’s training set. The common subset keeps rows that neither the controlled pair nor the released "
          "Probe trained on. Its membership was inferred from the released Probe’s errors, after the first version of this comparison was found to include training rows.</p>\n"
          "<p>With β = 2, the Probe overestimates δ by about 12 and marks every candidate as risk. With β = 0, it matches the released Probe closely. "
          "This indicates that the released Probe is consistent with β = 0, not the published β = 2. How the authors’ training arrived at this is unknown.</p></footer>")
    roles = [("Grouped β = 2", "By prompt", "2", "Yes", "No"), ("Official β = 2", "By candidate token", "2", "No", "Yes"),
             ("Official β = 0", "By candidate token", "0", "Yes", "Yes"), ("Released", "By candidate token (inferred)", "2 (published)", "Yes", "Reference")]
    cols = "".join(f'<col style="width:{w}%">' for w in (19, 27, 18, 18, 18))
    t4 = (f'<table class="text"><colgroup>{cols}</colgroup><thead><tr><th>Probe</th><th>Training split</th><th>β</th><th>Benchmarks<br>(Tables 1 and 2)</th><th>Controlled test<br>(Table 3)</th></tr></thead><tbody>'
          + "\n".join("<tr><th>" + r[0] + "</th>" + "".join(f"<th>{x}</th>" for x in r[1:]) + "</tr>" for r in roles) + "</tbody></table>")
    notes = [
        ("Scope", "Only Qwen2.5-7B-Instruct has been reproduced. The paper’s Llama-3.1 and Mistral-v0.3 results have not been tested."),
        ("Two comparisons", "Table 3 isolates β. In Tables 1 and 2, the difference between Grouped β = 2 and Official β = 0 combines β with the training split, so it must not be read as the effect of β alone. Official β = 2 was not benchmarked."),
        ("Main result", "@@MAIN@@"),
        ("Coverage", "All NQ, TriviaQA, TruthfulQA and FreshQA examples were scored. FActScore covers 499 of 500 topics; the name Francisco Urroz could refer to two people, so it was excluded for every method."),
        ("Reused judgments", "For Official β = 0, earlier judge replies were reused when the request was identical: 1,086 of 1,634 for TruthfulQA, 706 of 1,200 for FreshQA and 3,410 of 7,611 for FActScore. Replies for the Released Probe had priority, so these two methods may appear slightly closer than under independent judging."),
        ("Validation leakage", "The official split assigns candidate tokens, not prompts. Candidates from one decoding step share a hidden state and can fall on both sides, and the best epoch was chosen on the same validation rows. The correlations in Table 3 are therefore probably optimistic for unseen prompts. Overlap between the Probe training prompts and the benchmark questions was not checked."),
        ("Other limitations", "Each Probe was trained once. Intervals cover variation between questions only, without correction for multiple comparisons. DESCAPE uses a repetition penalty of 1.2, whereas Greedy and Beam Search use 1.0. GPU models varied between runs. Every method scores about 6 to 8 pp below the paper on TruthfulQA Truth, for unknown reasons."),
    ]
    p4 = '<h1><b>Table 4.</b> Probe variants and where each is used</h1>\n' + t4 + '<h1><b>Notes on interpretation</b></h1><div class="notes">' + "\n".join(f"<p><b>{a}.</b> {b}</p>" for a, b in notes) + "</div>"
    p4 = p4.replace("@@MAIN@@", main_result())
    html = ('<!doctype html><html lang="en"><meta charset="utf-8">\n<title>DESCAPE reproduction results — Qwen2.5-7B-Instruct</title>\n' + STYLE +
            "<body>" + "\n".join(page(i + 1, p) for i, p in enumerate((p1, p2, p3, p4))) + "</body></html>\n")
    (HERE / "DESCAPE_comparison.html").write_text(html)


def paired(task, k, other):
    d = np.array([a - b for a, b in zip(scores(task, "beta0")[k], scores(task, other)[k]) if None not in (a, b)])
    rng = np.random.default_rng(42)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    return 100 * d.mean(), *(100 * np.percentile(boot, [2.5, 97.5]))


def main_result():
    rel = {(t, k): paired(t, k, "released") for t in METRICS for k in METRICS[t]}
    beam = {(t, k): paired(t, k, "beam") for t in METRICS for k in METRICS[t]}
    off = [k for k, v in rel.items() if v[1] > 0 or v[2] < 0]
    assert off == [("triviaqa", "EM"), ("triviaqa", "F1")]
    up, down = [k for k, v in beam.items() if v[1] > 0], [k for k, v in beam.items() if v[2] < 0]
    assert up == [("nq", "F1")] and down == [("triviaqa", "SoftEM"), ("factscore", "Score")]
    f = lambda v: f"{num(v[0], '+.2f')} pp (95% interval {num(v[1], '+.2f')} to {num(v[2], '+.2f')})"  # noqa: E731
    return (f"Official β = 0 is within {max(abs(v[0]) for v in rel.values()):.2f} pp of Released on all twelve metrics. Only TriviaQA EM, {f(rel[off[0]])}, and F1, {f(rel[off[1]])}, "
            "have intervals that exclude zero. Against Beam Search, Official β = 0 is higher on NQ F1, lower on TriviaQA SoftEM and FActScore, and not clearly different on the other nine metrics. "
            "The reproduction therefore shows no consistent advantage for DESCAPE over Beam Search.")


def pdf():
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp}", "--no-pdf-header-footer",
                        f"--print-to-pdf={HERE / 'DESCAPE_comparison.pdf'}", (HERE / "DESCAPE_comparison.html").as_uri()], check=True, capture_output=True, timeout=60)


if __name__ == "__main__":
    build()
    pdf()
