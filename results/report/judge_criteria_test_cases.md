Scores of the AssetOpsBench judge on its six criteria for the two versions on the test cases, in the unit of `judge_table_test_cases.md`: percent, mean over the episodes of the share of the five calls that answer true.

| Criterion | What the judge is asked | Baseline | Optimized | Better |
|---|---|---|---|---|
| Task completion | Did the agent carry out all necessary actions, as the reference answer expects? | 0.0 | 0.0 | higher |
| Data retrieval accuracy | Did it use the right asset, sensors, and time period, and retrieve the required data? | 93.3 | 91.7 | higher |
| Generalized result verification | Does the result match the expected format, values, or outcome? | 0.0 | 0.0 | higher |
| Agent sequence correct | Were the agents or tools called in the right order? | 6.7 | 3.3 | higher |
| Clarity and justification | Is the response clear, supported by evidence, and free of contradictions with the expected behavior? | 6.7 | 0.0 | higher |
| Hallucinations | Does the agent claim success without the necessary actions or meaningful results, or make up a response? | 68.3 | 75.0 | lower |

The judge, its protocol, and the episodes are those of `judge_table_test_cases.md`. For hallucinations, true means that the judge finds one.
