# configs

The configurations of the experiments live in [`CausalDiagnosis/configs/`](../CausalDiagnosis/configs/), where every program finds a preset by its name. This table names the configuration of each reported experiment.

| Experiment | Configuration | Command |
| --- | --- | --- |
| Baseline profile of the full environment | [`layer_presets/deterioration.json`](../CausalDiagnosis/configs/layer_presets/deterioration.json), the preset with every layer, on a 5% sample of the test starts | `python -m CausalDiagnosis experiments run-episodes --config deterioration --agent causal --starts sampled --fraction 0.05 ...`, with the model options of README Section 6.4 |
| Server time per episode by layer | the six presets of [`layer_presets/`](../CausalDiagnosis/configs/layer_presets/), from `base` to `deterioration` | the same command with each preset |
| Timing of the diagnosis server, baseline and optimized | `deterioration` and `base`, development starts, set in [`time_mcp_server.py`](../CausalDiagnosis/scripts/time_mcp_server.py) | `bash scripts/run_baseline.sh`, `bash scripts/run_optimized.sh` |

The section Configuration presets and price tables of [`CausalDiagnosis/docs/experiments.md`](../CausalDiagnosis/docs/experiments.md) lists every preset with what it changes.
