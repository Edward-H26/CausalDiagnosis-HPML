# configs

The configurations of the experiments live in [`CausalDiagnosis/configs/`](../CausalDiagnosis/configs/), where `run-episodes` finds a preset by its name. This table names, for each experiment whose numbers the README reports, its configuration and its command, or why it has none.

| Experiment | Configuration | Command |
| --- | --- | --- |
| Whole episodes of the 12 test cases, Baseline and Optimized version | [`layer_presets/deterioration.json`](../CausalDiagnosis/configs/layer_presets/deterioration.json), the preset with every layer, on a 5% sample of the test starts | the commands of the next section, at commit `56bc47b` and at commit `4f5b348` |
| Preliminary experiment, CausalDiagnosis MCP time per episode by layer | the six presets of [`layer_presets/`](../CausalDiagnosis/configs/layer_presets/), from `base` to `deterioration` | the same `run-episodes` command with each preset, at commit `56bc47b` |
| Timing of the CausalDiagnosis MCP alone, the scripted episodes of Section 4 of the [README](../README.md) | [`layer_presets/deterioration.json`](../CausalDiagnosis/configs/layer_presets/deterioration.json) for the 12 episodes with deterioration, which the reference policies `greedy` and `random` play, and [`layer_presets/real_time.json`](../CausalDiagnosis/configs/layer_presets/real_time.json) for the 5 without it, which replay recorded calls of the agent | None, since it ran on a development tree. [`results/`](../results/README.md) holds its seconds and outputs. |
| The same comparison on the public commits, with other episodes | `deterioration` and `base`, practice cases, set in [`time_mcp_server.py`](../CausalDiagnosis/scripts/time_mcp_server.py) | `bash scripts/run_baseline.sh`, `bash scripts/run_optimized.sh` |
| The 10 practice cases, Baseline and Optimized version: the second check of correctness in Section 8 of the [README](../README.md), and the runs *Baseline, 10 practice cases* and *Optimized, 10 practice cases* of its Section 7 | [`layer_presets/deterioration.json`](../CausalDiagnosis/configs/layer_presets/deterioration.json) with guidance level 3 of the task description, on 10 development starts, which `--start-cap 10` draws with the registered seed of the development split | `python -m CausalDiagnosis experiments run-episodes --config deterioration --agent causal --servers aob --store couchdb --guidance 3 --model granite-3.3-8b-instruct --base-url http://127.0.0.1:30000/v1 --starts development --start-cap 10 --seeds 1 --first-seed 0`, at commit `56bc47b` and at commit `4f5b348` |
| CausalDiagnosis MCP time of the change that builds each sensor model once, the same 10 practice cases (Section 3 of the README, [`results/sensor_model_timing.csv`](../results/sensor_model_timing.csv)) | the configuration of the row above | the command of the row above, at commit `b94364f` and at commit `4f5b348` |
| Model requests per tool call of three agents (Section 3 of the README, [`results/requests_per_tool_call.csv`](../results/requests_per_tool_call.csv)) | [`layer_presets/base.json`](../CausalDiagnosis/configs/layer_presets/base.json) and [`layer_presets/real_time.json`](../CausalDiagnosis/configs/layer_presets/real_time.json), the agents `plan_execute`, `agent_as_tool`, and `causal`, with and without the CausalDiagnosis MCP, on 10 development starts, which `--start-cap 10` draws with the registered seed of the development split | None, since it ran on a development tree. Each run took the command of the practice cases above with its own preset and agent, without `--guidance`, and with `--no-diagnostics` for the runs without the MCP. |
| The base configuration with and without the CausalDiagnosis MCP (Section 8 of the README, [`results/no_mcp_outcomes.csv`](../results/no_mcp_outcomes.csv)) | [`layer_presets/base.json`](../CausalDiagnosis/configs/layer_presets/base.json), on the 5% sample of the test starts | Without the MCP, at commit `a566db1` of the branch [antony/cd-agent-no-mcp](https://github.com/Edward-H26/AssetOpsBench/tree/antony/cd-agent-no-mcp) of the fork: `python -m CausalDiagnosis.experiments.episode_runners.run_episodes --config base --servers aob --store couchdb --agent causal --no-diagnostics --model granite-3.3-8b-instruct --base-url <endpoint> --starts sampled --fraction 0.05 --replicate 1 --out <dir>`, and for the classifier hint the same command with `--no-mcp-hint` after `--no-diagnostics`, an option that main does not have. With the MCP, the same command without `--no-diagnostics`, at commit `2fdd9b1` of the main branch, the commit that the run report of the agent without the CausalDiagnosis MCP names for these runs. |
| LLM judge of AssetOpsBench (Section 8 of the README) on the episodes of the 12 test cases, in both versions and in the preliminary experiment ([`results/report/judge_table_test_cases.md`](../results/report/judge_table_test_cases.md)), and of the 10 practice cases, whose scores [`report/values.json`](../report/values.json) keeps as recorded | No preset. The judge Qwen3.8-27B-FP8, served with SGLang 0.5.19 on one A100 80 GB, under the protocol `paper` of [`episode_judge.py`](../CausalDiagnosis/frameworks/AssetOpsBench/LLM_Judges/episode_judge.py), 5 calls at temperature 0.3, over the run folders of those episodes | At commit `56bc47b`, the serving job [`serve_model.sbatch`](../CausalDiagnosis/cluster_jobs/2_serve_model/serve_model.sbatch) with `MODEL` and `JUDGE_MODEL` both naming the judge, whose step after serving ran `JUDGE_FOLDERS=<the run folders> JUDGE_WORKERS=1 bash CausalDiagnosis/cluster_jobs/3_run/run_judge.sh`, which calls the entry `judge-finished-runs` (`python -m CausalDiagnosis.frameworks.AssetOpsBench.LLM_Judges.judge_finished_runs`) on those folders |
| Replays of recorded calls (Section 3 of the README): plan sharing, several cores, asynchronous MCP, and n-gram speculative decoding | No preset. The first three replay the recorded calls to the CausalDiagnosis MCP in the 12 episodes of the preliminary experiment, and the last replays 100 recorded model requests of the CausalDiagnosis agent on the model server. | None, since programs outside this repository ran them. [`results/`](../results/README.md) holds their seconds and outputs. |

The section Configuration presets and price tables of [`CausalDiagnosis/docs/experiments.md`](../CausalDiagnosis/docs/experiments.md) describes the presets and what they change.

## Whole episodes of the 12 test cases

The Baseline is commit `56bc47b`, and the Optimized version is commit `4f5b348`. Both play with the same commands and the same settings. The two commits are older than `requirements.txt` and `scripts/download_dataset.sh`, so prepare the environment and the data on `main` first (Sections 6.1 and 6.2 of the [README](../README.md)).

**Model server.** SGLang 0.5.19, from the image `lmsysorg/sglang:v0.5.19-cu129`, serves the released weights on one GPU. The first command downloads them with the tool of Hugging Face, which uv runs as in the jobs of this repository. The second copies the chat template of the model with one change: the model reads a tool result under the role `tool_response`, the role that its documentation uses. The third runs in the image and starts the server.

```bash
uvx --from huggingface_hub hf download ibm-granite/granite-3.3-8b-instruct --revision 51dd4bc2ade4059a6bd87649d68aa11e4fb2529b --local-dir MODEL_FOLDER
python -m CausalDiagnosis agents model-adapters MODEL_FOLDER/tokenizer_config.json agent_chat_template.jinja
python -m sglang.launch_server --model-path MODEL_FOLDER --served-model-name granite-3.3-8b-instruct \
  --host 127.0.0.1 --port 30000 --context-length 131072 --dtype bfloat16 --enable-cache-report \
  --chat-template agent_chat_template.jinja
```

**Database.** The tool servers of AssetOpsBench read the CouchDB server that `COUCHDB_URL`, `COUCHDB_USERNAME`, and `COUCHDB_PASSWORD` name, version 3.5 (the image `couchdb:3.5` of [`docker-compose.yaml`](../src/couchdb/docker-compose.yaml)). It can start empty since the runner creates the databases of each episode and drops them after it.

**Episodes.** The model server above asks for no key, but the agent stops without `API_KEY`, so any text serves. `RUNS` and `PROFILES` are two folders outside the repository. The first run after each checkout also fits the models file of the CausalDiagnosis MCP for the code of that commit, which takes some minutes, before its first episode.

```bash
export API_KEY=local
for commit in 56bc47b 4f5b348; do
  git checkout $commit
  python -m CausalDiagnosis experiments run-episodes --config deterioration --agent causal --servers aob --store couchdb \
    --model granite-3.3-8b-instruct --base-url http://127.0.0.1:30000/v1 --starts sampled --replicate 1 --fraction 0.05 \
    --seeds 3 --first-seed 0 --out RUNS/$commit
  python -m CausalDiagnosis performance profile-table RUNS/$commit/deterioration_* --out PROFILES/$commit
done
git checkout main
```

The last command of the loop divides each episode into its stages, the seconds of [`results/test_cases_episodes.csv`](../results/test_cases_episodes.csv). The folders of the two reported runs are not in the repository. [`results/`](../results/README.md) holds their measurements per episode, and the dashboard lists the two runs as *Baseline, 12 test cases* and *Optimized, 12 test cases* (Section 7 of the README).

- **Test cases:** `--starts sampled --replicate 1 --fraction 0.05` selects the 12 test cases 50, 51, 56, 57, 59, 68, 70, 71, 76, 77, 85, and 89. With these starts, `--seeds` and `--first-seed` change nothing. They stand in the command because the reported runs carried them.
- **Clock:** the layer `real_time` of the preset sets the real-time clock (`clock_mode` is `generation_time`), so the command needs no option for it. One cycle of the rig is 60 s, and every 10 s that the agent spends between its calls, mostly on the generation of the model, move the episode by one cycle. The time inside a call to the CausalDiagnosis MCP is not charged, so a faster CausalDiagnosis MCP shortens the episode and leaves the clock of the rig as it is.
- **Defaults:** temperature zero, guidance level 2 of the task description, master seed 42, and a limit of 1,800 s per episode.
- **Order:** the runner plays one episode at a time and empties the cache of the model server before each episode. The reported session started the model server anew for each version and played the Optimized version first.
