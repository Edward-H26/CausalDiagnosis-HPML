Scores of the AssetOpsBench judge per row, in percent: mean over the episodes of the share of the five calls that answer true; beside it the verifier as recorded.

Tag: The 12 test cases of the preliminary experiment (Dec 1), one episode per case, agent granite-3.3-8b-instruct, judge Qwen3.8-27B-FP8 served with SGLang 0.5.19 on one A100 80GB, protocol paper (5 calls, temperature 0.3); the rows "Baseline, 12 test cases" and "Preliminary experiment (Dec 1)" run the first version of the code, the row "Optimized, 12 test cases" the optimized version; AssetOpsBench used llama-4-maverick.

| Row | Episodes (valid) | Starts | TC | DRA | RV | Records cut | Failed calls | Verifier pass | Judge pass | 2x2 judge/verifier (both, judge only, verifier only, neither) | kappa |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Optimized, 12 test cases: CausalDiagnosis agent with MCP (12 of 12 judge prompts cut) | 12 (12) | 12 | 0.0 | 91.7 | 0.0 | 12 | 0 | 0/12 | 0/12 | 0, 0, 0, 12 |  |
| Baseline, 12 test cases: CausalDiagnosis agent with MCP (11 of 12 judge prompts cut) | 12 (12) | 12 | 0.0 | 93.3 | 0.0 | 11 | 0 | 0/12 | 0/12 | 0, 0, 0, 12 |  |
| Preliminary experiment (Dec 1), judged Dec 16: CausalDiagnosis agent with MCP (9 of 12 judge prompts cut) | 12 (12) | 12 | 0.0 | 91.7 | 0.0 | 9 | 0 | 4/12 | 0/12 | 0, 0, 4, 8 |  |

Intervals: by the registered rule (registered_analysis.json, intervals.min_clusters 30) a cell of a row with fewer start combinations prints its estimate alone; 3 of 3 rows lie below it and print no interval. Where printed, the interval is the percentile interval of cluster_bootstrap (10,000 resamples, seed 0), one cluster per episode; the CSV keeps its ends for every row, for the record only. A row with cut judge prompts names their count in its label. Kappa is empty when either rater puts every episode on one side. Verifier pass: the pass column of scores.csv as recorded.

Verifier pass as recorded: "Baseline, 12 test cases" and "Optimized, 12 test cases" count the verifier of the shipped rule; the "Preliminary experiment (Dec 1)" rows hold seeds 50 and 71, the two passes after a failure under the rule of Dec 1.
