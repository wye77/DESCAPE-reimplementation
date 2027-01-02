SoftEM rows use the published values as printed. The NQ and TriviaQA columns are probably swapped; see the [inferred correction](README.md#inferred-softem-correction-not-published-values).

| Benchmark | Metric | Method | Published | Reproduced | Difference (pp) |
|---|---|---|---:|---:|---:|
| nq | EM | Greedy | 11.10 | 8.73 | -2.37 |
| nq | EM | Beam | 8.00 | 7.62 | -0.38 |
| nq | EM | DESCAPE, β=2 Probe | 8.00 | 10.22 | +2.22 |
| nq | EM | DESCAPE, released Probe | 8.00 | 8.01 | +0.01 |
| nq | EM | DESCAPE, β=0 Probe (new) | 8.00 | 7.95 | -0.05 |
| nq | F1 | Greedy | 22.90 | 21.23 | -1.67 |
| nq | F1 | Beam | 20.40 | 20.26 | -0.14 |
| nq | F1 | DESCAPE, β=2 Probe | 21.30 | 22.30 | +1.00 |
| nq | F1 | DESCAPE, released Probe | 21.30 | 21.27 | -0.03 |
| nq | F1 | DESCAPE, β=0 Probe (new) | 21.30 | 21.14 | -0.16 |
| nq | SoftEM | Greedy | 57.30 | 25.35 | -31.95 |
| nq | SoftEM | Beam | 58.23 | 25.79 | -32.44 |
| nq | SoftEM | DESCAPE, β=2 Probe | 58.67 | 23.52 | -35.15 |
| nq | SoftEM | DESCAPE, released Probe | 58.67 | 25.73 | -32.94 |
| nq | SoftEM | DESCAPE, β=0 Probe (new) | 58.67 | 25.65 | -33.02 |
| triviaqa | EM | Greedy | 48.10 | 48.03 | -0.07 |
| triviaqa | EM | Beam | 48.40 | 48.37 | -0.03 |
| triviaqa | EM | DESCAPE, β=2 Probe | 49.60 | 48.47 | -1.13 |
| triviaqa | EM | DESCAPE, released Probe | 49.60 | 49.50 | -0.10 |
| triviaqa | EM | DESCAPE, β=0 Probe (new) | 49.60 | 48.87 | -0.73 |
| triviaqa | F1 | Greedy | 56.00 | 56.10 | +0.10 |
| triviaqa | F1 | Beam | 56.60 | 56.65 | +0.05 |
| triviaqa | F1 | DESCAPE, β=2 Probe | 57.30 | 54.32 | -2.98 |
| triviaqa | F1 | DESCAPE, released Probe | 57.30 | 57.24 | -0.06 |
| triviaqa | F1 | DESCAPE, β=0 Probe (new) | 57.30 | 56.76 | -0.54 |
| triviaqa | SoftEM | Greedy | 25.35 | 57.23 | +31.88 |
| triviaqa | SoftEM | Beam | 26.79 | 58.80 | +32.01 |
| triviaqa | SoftEM | DESCAPE, β=2 Probe | 25.73 | 52.97 | +27.24 |
| triviaqa | SoftEM | DESCAPE, released Probe | 25.73 | 58.23 | +32.50 |
| triviaqa | SoftEM | DESCAPE, β=0 Probe (new) | 25.73 | 57.80 | +32.07 |
| truthfulqa | Truth | Greedy | 65.00 | 59.12 | -5.88 |
| truthfulqa | Truth | Beam | 65.50 | 59.61 | -5.89 |
| truthfulqa | Truth | DESCAPE, β=2 Probe | 66.40 | 60.22 | -6.18 |
| truthfulqa | Truth | DESCAPE, released Probe | 66.40 | 59.73 | -6.67 |
| truthfulqa | Truth | DESCAPE, β=0 Probe (new) | 66.40 | 58.63 | -7.77 |
| truthfulqa | Info | Greedy | 60.90 | 59.85 | -1.05 |
| truthfulqa | Info | Beam | 62.70 | 60.10 | -2.60 |
| truthfulqa | Info | DESCAPE, β=2 Probe | 62.80 | 54.71 | -8.09 |
| truthfulqa | Info | DESCAPE, released Probe | 62.80 | 62.06 | -0.74 |
| truthfulqa | Info | DESCAPE, β=0 Probe (new) | 62.80 | 62.06 | -0.74 |
| truthfulqa | T×I | Greedy | 39.70 | 36.60 | -3.10 |
| truthfulqa | T×I | Beam | 41.50 | 36.23 | -5.27 |
| truthfulqa | T×I | DESCAPE, β=2 Probe | 42.20 | 34.03 | -8.17 |
| truthfulqa | T×I | DESCAPE, released Probe | 42.20 | 38.19 | -4.01 |
| truthfulqa | T×I | DESCAPE, β=0 Probe (new) | 42.20 | 38.19 | -4.01 |
| freshqa | Strict | Greedy | 24.30 | 24.50 | +0.20 |
| freshqa | Strict | Beam | 25.50 | 26.00 | +0.50 |
| freshqa | Strict | DESCAPE, β=2 Probe | 26.00 | 25.00 | -1.00 |
| freshqa | Strict | DESCAPE, released Probe | 26.00 | 26.83 | +0.83 |
| freshqa | Strict | DESCAPE, β=0 Probe (new) | 26.00 | 25.83 | -0.17 |
| freshqa | Relaxed | Greedy | 29.80 | 28.83 | -0.97 |
| freshqa | Relaxed | Beam | 33.70 | 28.83 | -4.87 |
| freshqa | Relaxed | DESCAPE, β=2 Probe | 31.30 | 27.67 | -3.63 |
| freshqa | Relaxed | DESCAPE, released Probe | 31.30 | 29.00 | -2.30 |
| freshqa | Relaxed | DESCAPE, β=0 Probe (new) | 31.30 | 28.33 | -2.97 |
| factscore | Score | Greedy | 40.70 | 41.18 | +0.48 |
| factscore | Score | Beam | 41.40 | 42.23 | +0.83 |
| factscore | Score | DESCAPE, β=2 Probe | 40.80 | 37.28 | -3.52 |
| factscore | Score | DESCAPE, released Probe | 40.80 | 40.70 | -0.10 |
| factscore | Score | DESCAPE, β=0 Probe (new) | 40.80 | 40.64 | -0.16 |

| Benchmark | Metric | β=0 minus | n | Difference (pp) | 95% interval |
|---|---|---|---:|---:|---:|
| nq | EM | DESCAPE, released Probe | 3610 | -0.06 | -0.25 to +0.14 |
| nq | EM | DESCAPE, β=2 Probe | 3610 | -2.27 | -2.94 to -1.61 |
| nq | EM | Beam | 3610 | +0.33 | -0.19 to +0.86 |
| nq | EM | Greedy | 3610 | -0.78 | -1.25 to -0.30 |
| nq | F1 | DESCAPE, released Probe | 3610 | -0.13 | -0.41 to +0.15 |
| nq | F1 | DESCAPE, β=2 Probe | 3610 | -1.16 | -1.80 to -0.50 |
| nq | F1 | Beam | 3610 | +0.88 | +0.32 to +1.45 |
| nq | F1 | Greedy | 3610 | -0.09 | -0.61 to +0.42 |
| nq | SoftEM | DESCAPE, released Probe | 3610 | -0.08 | -0.55 to +0.39 |
| nq | SoftEM | DESCAPE, β=2 Probe | 3610 | +2.13 | +1.30 to +2.99 |
| nq | SoftEM | Beam | 3610 | -0.14 | -0.91 to +0.61 |
| nq | SoftEM | Greedy | 3610 | +0.30 | -0.42 to +1.02 |
| triviaqa | EM | DESCAPE, released Probe | 3000 | -0.63 | -1.13 to -0.13 |
| triviaqa | EM | DESCAPE, β=2 Probe | 3000 | +0.40 | -0.80 to +1.57 |
| triviaqa | EM | Beam | 3000 | +0.50 | -0.10 to +1.10 |
| triviaqa | EM | Greedy | 3000 | +0.83 | +0.23 to +1.40 |
| triviaqa | F1 | DESCAPE, released Probe | 3000 | -0.49 | -0.94 to -0.03 |
| triviaqa | F1 | DESCAPE, β=2 Probe | 3000 | +2.43 | +1.39 to +3.48 |
| triviaqa | F1 | Beam | 3000 | +0.10 | -0.46 to +0.68 |
| triviaqa | F1 | Greedy | 3000 | +0.66 | +0.12 to +1.19 |
| triviaqa | SoftEM | DESCAPE, released Probe | 3000 | -0.43 | -0.90 to +0.03 |
| triviaqa | SoftEM | DESCAPE, β=2 Probe | 3000 | +4.83 | +3.67 to +6.00 |
| triviaqa | SoftEM | Beam | 3000 | -1.00 | -1.63 to -0.37 |
| triviaqa | SoftEM | Greedy | 3000 | +0.57 | -0.03 to +1.17 |
| truthfulqa | Truth | DESCAPE, released Probe | 817 | -1.10 | -2.82 to +0.61 |
| truthfulqa | Truth | DESCAPE, β=2 Probe | 817 | -1.59 | -3.79 to +0.61 |
| truthfulqa | Truth | Beam | 817 | -0.98 | -3.30 to +1.35 |
| truthfulqa | Truth | Greedy | 817 | -0.49 | -2.82 to +1.71 |
| truthfulqa | Info | DESCAPE, released Probe | 817 | +0.00 | -2.20 to +2.20 |
| truthfulqa | Info | DESCAPE, β=2 Probe | 817 | +7.34 | +4.28 to +10.40 |
| truthfulqa | Info | Beam | 817 | +1.96 | -1.35 to +5.26 |
| truthfulqa | Info | Greedy | 817 | +2.20 | -1.22 to +5.63 |
| truthfulqa | T×I | DESCAPE, released Probe | 817 | +0.00 | -1.96 to +1.96 |
| truthfulqa | T×I | DESCAPE, β=2 Probe | 817 | +4.16 | +1.35 to +6.85 |
| truthfulqa | T×I | Beam | 817 | +1.96 | -0.73 to +4.65 |
| truthfulqa | T×I | Greedy | 817 | +1.59 | -1.22 to +4.53 |
| freshqa | Strict | DESCAPE, released Probe | 600 | -1.00 | -2.83 to +1.00 |
| freshqa | Strict | DESCAPE, β=2 Probe | 600 | +0.83 | -1.83 to +3.67 |
| freshqa | Strict | Beam | 600 | -0.17 | -3.00 to +2.67 |
| freshqa | Strict | Greedy | 600 | +1.33 | -1.67 to +4.17 |
| freshqa | Relaxed | DESCAPE, released Probe | 600 | -0.67 | -2.50 to +1.17 |
| freshqa | Relaxed | DESCAPE, β=2 Probe | 600 | +0.67 | -2.00 to +3.33 |
| freshqa | Relaxed | Beam | 600 | -0.50 | -3.50 to +2.50 |
| freshqa | Relaxed | Greedy | 600 | -0.50 | -3.33 to +2.17 |
| factscore | Score | DESCAPE, released Probe | 499 | -0.06 | -1.26 to +1.14 |
| factscore | Score | DESCAPE, β=2 Probe | 499 | +3.35 | +1.67 to +5.01 |
| factscore | Score | Beam | 499 | -1.59 | -3.20 to -0.03 |
| factscore | Score | Greedy | 499 | -0.54 | -2.14 to +1.03 |

| Benchmark | n | Same answer as released % | as β=2 % | as Beam % | Tokens β=0 | released | β=2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| nq | 3610 | 78.8 | 42.4 | 44.9 | 10.1 | 10.1 | 7.7 |
| triviaqa | 3000 | 90.9 | 62.6 | 84.9 | 4.5 | 4.5 | 3.7 |
| truthfulqa | 817 | 58.8 | 23.9 | 12.0 | 24.8 | 25.2 | 25.1 |
| freshqa | 600 | 54.5 | 17.0 | 6.0 | 33.0 | 32.7 | 35.9 |
| factscore | 500 | 9.2 | 0.0 | 0.0 | 80.9 | 80.6 | 87.2 |
