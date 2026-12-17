# configs

The configurations of the experiments live in [`CausalDiagnosis/configs/`](../CausalDiagnosis/configs/), where every program finds a preset by its name. This table names the configuration of each reported experiment.

| Experiment | Configuration | Command |
| --- | --- | --- |
| Whole episodes of the 12 test cases, Baseline and Optimized version | [`layer_presets/deterioration.json`](../CausalDiagnosis/configs/layer_presets/deterioration.json), the preset with every layer, on a 5% sample of the test starts | the commands of the next section, at commit `56bc47b` and at commit `4f5b348` |
| Preliminary experiment, server time per episode by layer | the six presets of [`layer_presets/`](../CausalDiagnosis/configs/layer_presets/), from `base` to `deterioration` | the same `run-episodes` command with each preset, at commit `56bc47b` |
| Timing of the CausalDiagnosis MCP alone, the scripted episodes of Section 4 of the [README](../README.md) | [`layer_presets/deterioration.json`](../CausalDiagnosis/configs/layer_presets/deterioration.json) for the 12 episodes with deterioration, which the reference policies `greedy` and `random` play, and [`layer_presets/real_time.json`](../CausalDiagnosis/configs/layer_presets/real_time.json) for the 5 without it, which replay recorded calls of the agent | None, since it ran on a development tree. [`results/`](../results/README.md) holds its seconds and outputs. |
| The same comparison on the public commits, with other episodes | `deterioration` and `base`, practice cases, set in [`time_mcp_server.py`](../CausalDiagnosis/scripts/time_mcp_server.py) | `bash scripts/run_baseline.sh`, `bash scripts/run_optimized.sh` |

The section Configuration presets and price tables of [`CausalDiagnosis/docs/experiments.md`](../CausalDiagnosis/docs/experiments.md) lists every preset with what it changes.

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

**Database.** The tool servers of AssetOpsBench read the CouchDB server that `COUCHDB_URL`, `COUCHDB_USERNAME`, and `COUCHDB_PASSWORD` name, version 3.5 (the image `couchdb:3.5` of [`docker-compose.yaml`](../src/couchdb/docker-compose.yaml)). It can start empty, because the runner creates the databases of each episode and drops them after it.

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
- **Clock:** the layer `real_time` of the preset sets the real-time clock (`clock_mode` is `generation_time`), so the command needs no option for it. One cycle of the rig is 60 s, and every 10 s that the agent spends between its calls, mostly on the generation of the model, move the episode by one cycle. The time inside a call to the CausalDiagnosis MCP is not charged, so a faster server shortens the episode and leaves the clock of the rig as it is.
- **Defaults:** temperature zero, guidance level 2 of the task description, master seed 42, and a limit of 1,800 s per episode.
- **Order:** the runner plays one episode at a time and empties the cache of the model server before each episode. The reported session started the model server anew for each version and played the Optimized version first.
