# results

The tables behind the numbers of the [course README](../README.md), all preliminary as its Section 4 states. [`values.csv`](values.csv) holds one row per measured number of Sections 3 and 4 of the README: its name, its value, the text the README shows, its unit, what it is, and where it comes from, a table and column of this folder or a formula over other rows. Every value is recomputed from these tables and equals the number of the report and the presentation.

| File | Rows | What each row holds |
| --- | --- | --- |
| [`values.csv`](values.csv) | one per number | name, value, shown, unit, description, source |
| [`baseline_episodes.csv`](baseline_episodes.csv) | 12 | one baseline episode of the full environment (preset `deterioration`): its seed, its total seconds, the seconds of the language model, the diagnosis server, the server starts and everything else, its model requests, and its calls to the diagnosis server |
| [`baseline_by_configuration.csv`](baseline_by_configuration.csv) | 72 | the diagnosis server seconds of one episode on one of the six presets, from the simplest (`base`) to the full one (`deterioration`) |
| [`baseline_server_calls.csv`](baseline_server_calls.csv) | 160 | the seconds of one call to the diagnosis server in the 12 baseline episodes, in the order of the calls |
| [`server_timing_episodes.csv`](server_timing_episodes.csv) | 12 | the diagnosis server seconds of one scripted episode with deterioration in two runs of the baseline server and two of the optimized server, longest baseline first, and the speedup of the means |
| [`server_timing_runs.csv`](server_timing_runs.csv) | 8 | the total diagnosis server seconds of one timed run, with its position in the order of the runs |
| [`async_first_ranking.csv`](async_first_ranking.csv) | 2 | one timing of the recorded baseline episodes: its episodes, its server calls, the diagnosis server seconds per episode, and the mean seconds of the first ranking of an episode, which asynchronous MCP can overlap with the model when that ranking falls in the same turn as the orientation request with which the model opens a planning turn |
| [`several_cores_timing.csv`](several_cores_timing.csv) | 4 | the diagnosis server seconds of the 12 episodes in two runs, timed on the cores of a cluster node on an earlier tree, with one worker or with a draft worker pool of 2, 4 or 8 threads |
| [`requests_per_tool_call.csv`](requests_per_tool_call.csv) | 12 | the model requests per tool call of one agent on one preset, with or without the CausalDiagnosis MCP, over 10 episodes |
| [`figures/`](figures/) | 2 | the figures of the README |

**Baseline profile.** The 12 episodes are a 5% sample of the test starts drawn with fixed seeds, and the same 12 seeds play every preset. Each episode ran alone at commit `56bc47b` on one NVIDIA A100 80 GB with the model served as Section 2 of the README states. The stage profile (`python -m CausalDiagnosis performance profile-table`) divides each episode by the timestamps of every model request, tool call, and server start, so the four stages sum to the total.

**Server timing.** The scripted episodes send the same calls to the baseline server and to the server with the first two changes, as the measurement method of Section 4 of the README describes. Each server ran twice in a balanced order (baseline, optimized, optimized, baseline). In the runs with deterioration, positions 3 and 4 timed a third server variant that the README does not report. A total of the README is the mean of the two runs of a server.

**Speed of the designed changes.** The three numbers are means over the 12 episodes, and each names its own measurement. Asynchronous MCP comes from the first ranking of the recorded baseline episodes. Several cores were timed on the cores of a cluster node on an earlier tree of the server, whose seconds are totals over the 12 episodes, about 18 s per episode, so the saving reads against those seconds and not against the 217 s per episode of the baseline profile. The plan walks come from a replay of the 12 episodes on one worker.

The array bytes copied, the byte comparison of the outputs, the speculative decoding probe, and the protocol of the judge have no table of their own, and their rows in `values.csv` name their source.
