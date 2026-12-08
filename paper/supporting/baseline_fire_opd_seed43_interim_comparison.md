# Seed43 200-step Interim Method Comparison

## Protocol

- Training budget: 200 optimizer steps
- Seed: 43
- Evaluation: GSM8K, MATH, Minerva Math, Gaokao 2023 EN, College Math, OlympiadBench
- Samples: 10,469 in total
- FiRe configuration: teacher-confidence weighting, valid-mean normalization, top-80% retention
- Purified configuration: reference-only component subtraction, lambda=1.0
- PACED configuration: student pass-rate frontier weighting, alpha=beta=0.5
- Status: single-seed interim comparison; PGTM vs Dense JSD main result remains multi-seed

## Results

| Benchmark | Dense JSD | FiRe-OPD-style | Purified OPSD | PACED | PGTM weighted |
|---|---:|---:|---:|---:|---:|
| GSM8K | 33.4 | 24.6 | 27.1 | 24.0 | 39.7 |
| MATH | 38.7 | 31.8 | 33.0 | 33.4 | 44.9 |
| Minerva Math | 7.7 | 7.4 | 8.5 | 9.9 | 11.0 |
| Gaokao 2023 EN | 26.5 | 24.2 | 26.0 | 23.9 | 33.8 |
| College Math | 31.9 | 29.2 | 29.8 | 28.0 | 33.7 |
| OlympiadBench | 16.7 | 15.9 | 17.6 | 16.6 | 19.0 |
| Macro mean | 25.82 | 22.18 | 23.67 | 22.63 | 30.35 |

| Method | Empty | Empty Rate | Timeout | Delta vs Dense |
|---|---:|---:|---:|---:|
| Dense JSD | 4223 | 40.34% | 15 | 0.00 pp |
| FiRe-OPD-style | 5197 | 49.64% | 11 | -3.64 pp |
| Purified OPSD | 4983 | 47.60% | 6 | -2.15 pp |
| PACED | 4841 | 46.24% | 6 | -3.19 pp |
| PGTM weighted | 3255 | 31.09% | 15 | +4.53 pp |

In this seed43 interim comparison, PGTM weighted is best among the tested configurations: it leads all six benchmarks, improves over Dense JSD by 4.53 pp, and produces 968 fewer empty responses. Purified OPSD, PACED, and FiRe-OPD-style trail Dense JSD by 2.15, 3.19, and 3.64 pp, respectively.

This supports a limited claim about the tested 200-step math OPSD configurations, not a general claim across seeds or against the original papers. The FiRe-OPD-style run is a same-framework reproduction rather than the official implementation, and all three additional methods currently have only seed43. Multi-seed runs should replace this interim comparison before it is treated as a final external-baseline result.
