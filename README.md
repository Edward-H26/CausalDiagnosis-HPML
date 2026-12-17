# HPML Final Project: Causal Diagnosis and Intervention Evaluation for AssetOpsBench

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

This repository holds the full history of [Edward-H26/AssetOpsBench](https://github.com/Edward-H26/AssetOpsBench), a fork of [IBM AssetOpsBench](https://github.com/IBM/AssetOpsBench), with the course files at its root. Everything the project adds lives in [`CausalDiagnosis/`](CausalDiagnosis/), whose [developer guide](CausalDiagnosis/README.md) holds the architecture and every command. The README of AssetOpsBench itself is [`README_AssetOpsBench.md`](README_AssetOpsBench.md).

---

## Team Information

- **Team ID:** 2
- **Members:**
  - Qiran Hu (qh2332, GitHub: [@Edward-H26](https://github.com/Edward-H26)): repair agent, CausalDiagnosis MCP, and verifier
  - Peter Chen (yc4953, GitHub: [@Yanzhen-CN](https://github.com/Yanzhen-CN)): repair orders of the agent, episode trace, and episodes on the cluster
  - Minghao Liu (ml5312, GitHub: [@Marekkel](https://github.com/Marekkel)): faster CausalDiagnosis MCP
  - Antony W. Zhuang (az3001, GitHub: [@AntonyZhuang](https://github.com/AntonyZhuang)): stage timing, step prices and starting states, parts of the agent for other datasets, fixes to the reference agents, and the preliminary experiment
  - Xinmian Sun (xs2632, GitHub: [@SUNXINMIAN](https://github.com/SUNXINMIAN)): IndustryAssetEQA and FaultArena, and plan reading and memory of the agent for other datasets

### Contribution Statements

- **Qiran Hu:** Built the repair agent, the CausalDiagnosis MCP, and the verifier, then made the MCP build each sensor model once and reuse a cached state only when its inputs are unchanged. Files: `CausalDiagnosis/agents/Causal_Diagnosis_Agent/`, `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/`, `CausalDiagnosis/environment/Causal_Diagnosis_Environment/verifier/`, `CausalDiagnosis/scripts/`. Workflow steps: *Baseline*, *Form a hypothesis*, *Optimize*, *Re-measure*, *Validate correctness and quality*.
- **Peter Chen:** Made the agent order repairs only for parts it holds faulty and track them across episodes, wrote the episode trace and its checks, and ran episodes on the cluster. Files: `CausalDiagnosis/agents/Causal_Diagnosis_Agent/plan/`, `CausalDiagnosis/utils/episode_trace.py`, `CausalDiagnosis/experiments/run_verification/`. Workflow steps: *Baseline*, *Validate correctness and quality*.
- **Minghao Liu:** Made the CausalDiagnosis MCP faster by copying the sensor data once per cycle and continuing from a cached state, and later let the repair plans share their common start. Files: `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/belief/`. Workflow steps: *Identify the bottleneck*, *Form a hypothesis*, *Optimize*, *Re-measure*.
- **Antony W. Zhuang:** Timed the stages of an episode, set the step prices and starting states, wrote parts of the agent for other datasets, fixed the AssetOpsBench reference agents, ran the preliminary experiment, and measured the pass rate. Files: `CausalDiagnosis/environment/`, `CausalDiagnosis/performance/stage_profile.py`, `CausalDiagnosis/agents/Causal_Diagnosis_Agent_next/`, `CausalDiagnosis/frameworks/AssetOpsBench/`. Workflow steps: *Baseline*, *Measure*, *Explain the result*.
- **Xinmian Sun:** Connected two more benchmarks, IndustryAssetEQA and FaultArena, to the agent for other datasets, and wrote how that agent reads its plan and remembers what it found. Files: `CausalDiagnosis/datasets/`, `CausalDiagnosis/frameworks/IndustryAssetEQA/`, `CausalDiagnosis/frameworks/FaultArena/`. Workflow steps: *Validate correctness and quality*.

Teammates worked on branches of the fork. Each branch was reviewed, and its accepted changes reached main in commits that carry the teammate's co-author line.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/Edward-H26/CausalDiagnosis-HPML |
| Experiment-tracking dashboard (public) | https://forge.coreweave.com/wandb/causal-diagnosis/causal-diagnosis-dev/reports/--VmlldzoxODQ0Nzg3MQ |
| Episode explorer, every step of the 12 test cases in the Baseline and the Optimized version (public) | https://hpml-page.github.io/ |
| Final report | [`deliverables/Team2_HPML_Final_Report.pdf`](deliverables/Team2_HPML_Final_Report.pdf) |
| Final presentation | [`deliverables/Team2_HPML_Final_Presentation.pptx`](deliverables/Team2_HPML_Final_Presentation.pptx), with its PDF [`deliverables/Team2_HPML_Final_Presentation.pdf`](deliverables/Team2_HPML_Final_Presentation.pdf) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

CausalDiagnosis is an industrial gym environment on the tool servers of AssetOpsBench, in which a language-model agent diagnoses the hidden faults of a hydraulic test rig and repairs them through tool calls over the Model Context Protocol (MCP). The project optimizes **inference**, the wall-clock time of one agent episode with one episode in flight on one GPU, because the duration of an episode bounds how many evaluation and training episodes a GPU budget allows. The bottleneck is **compute on the CPU**: the CausalDiagnosis MCP, the diagnosis server of the environment, takes 55% of a Baseline episode, because every MCP call replays the evidence of the episode from its first cycle, while the model and the server wait for each other turn by turn.

---

## 2. Model and Setup

- **Model:** granite-3.3-8b-instruct in bfloat16, with a context of 131,072 tokens, at temperature zero
- **Framework:** SGLang 0.5.19 for serving the model, Python 3.12.13, and version 1.26.0 of the MCP package for the environment and its tool servers
- **Dataset:** [Condition monitoring of hydraulic systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems), UCI dataset 447, working cycles of 60 s on 17 sensor channels under all 144 combinations of the conditions of a cooler, a valve, a pump, and the accumulators, license CC BY 4.0
- **Changes from the upstream implementation:** a fork of [IBM AssetOpsBench](https://github.com/IBM/AssetOpsBench). Everything the fork adds is in `CausalDiagnosis/`: the environment with its deterministic verifier, the action server, the CausalDiagnosis MCP, the CausalDiagnosis agent, the experiments, the evaluation, and the stage profile
- **Hardware:** the episode profile ran on one Google Cloud a2-ultragpu-1g machine with one NVIDIA A100 80 GB. The server timing ran on a shared cluster node with an Intel Xeon Platinum 8460Y+, two CPUs for the job

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** commit `56bc47b` with the serving settings of Section 2. The Baseline plays the 12 test cases of the full environment (every layer, including deterioration), a 5% sample of the test starts drawn with fixed seeds and played one at a time on one A100, and an episode takes 453 s on average (252 s to 881 s): the CausalDiagnosis MCP 249 s (55%), the language model 169 s (37%), and the server starts 25 s. A test case starts with one or two faulty parts, and a practice case, one of the cases used while building, with three or four.
- **Bottleneck:** compute on the CPU in the CausalDiagnosis MCP. The stage profile (`python -m CausalDiagnosis performance profile-table`) divides each episode by the timestamps of every model request and tool call. The first server call of a Baseline episode takes 6.5 s on average and the last 25.5 s, because every call replays the evidence from the first cycle and, under deterioration, the filter copies its arrays at every branch of the states. In a preliminary experiment, an earlier run of the baseline version on the same test cases on another machine, the server takes 9.1, 4.9, 22, 25, and 22 s per episode on the five lower configurations and 217 s with deterioration, so the cost is specific to the layer in which the state of the asset changes at random. The model and the server alternate, so each waits while the other works, and the two agents released with AssetOpsBench send 3.6 to 5.2 model requests per tool call where the CausalDiagnosis agent sends 0.5 to 1.4.

![The mean Baseline episode of the 12 test cases by stage, and one of these episodes, in which the model and the server take turns](results/figures/baseline_profile.png)

*The mean Baseline episode of the 12 test cases by stage, with one standard deviation over the 12 cases, and one of these episodes over time.*

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Under deterioration a random drop in condition changes none of the sensor arrays of a filter state, yet the baseline copies them at every branch | Copy the sensor data once: carry a row index through the branches and copy the arrays once per cycle | far fewer copied bytes at equal arrays | with the next row, server time 234 s to 67 s on 12 scripted episodes with deterioration, 71% less, and 546 GB to 58 GB copied, 89% less |
| Every call replays the evidence from the first cycle | Continue from the last cycle: keep the filters of the latest replays and resume when the earlier evidence is unchanged | a call pays only for its new cycles | measured jointly with the row above |
| The server rebuilds its sensor model whenever a reading arrives | Build each sensor model once: one sensor model per recorded block, not rebuilt when a reading arrives | no rebuild between readings. The three changes together were predicted to cut the server time by 55% to 80%, a prediction registered before the runs for the comparison on the practice cases | measured jointly with the two rows above in the Optimized version of Section 4, which also stops padding each build of the sensor model to a fixed time budget: server time per episode 249 s to 74 s on the 12 test cases, 70% less, and the two versions take different steps only in cases 50 and 57; not timed alone |
| The forward walks of the candidate repair plans repeat a common start | Share the common start of the repair plans | the common start computed once | built, to be measured |
| Storing a prediction rewrites the stored ones | Store predictions without rewriting them | no rewrite per prediction | built, to be measured |
| The fits of the sensor model and the replays are independent but run on one core | Several cores: run the fits and replays side by side in worker processes | the fits and replays run side by side on separate cores | designed; a draft of the worker pool saves 1.3 s to 1.4 s on average per episode, timed on 8 cores of a cluster node on an earlier tree; one repair plan per core saves at most 0.4 s on average per episode, from a replay on one worker |
| The controller waits for the reply of the model and only then calls the CausalDiagnosis MCP | Asynchronous MCP: rank while the model still writes | the model and the server intervals overlap | designed; saves at most 0.95 s on average per episode, from the first ranking of recorded episodes, and only when a ranking falls in the same turn as the orientation request with which the model opens a planning turn |
| The sensor reads of one turn are independent but go one after another | Parallel calls: send the reads of a turn at once and await them jointly | the reads of a turn are awaited jointly | designed, to be measured |
| A plan of several steps stops at the first result that requires a decision, and the model writes again | Code mode: one reply carries a short program that calls the tools and branches on their results | one model request covers the decisions the program encodes | built in part, to be measured |
| The model writes more tokens than a plan needs | One-line plans | fewer tokens per plan | designed, to be measured |
| The model writes more tokens than a plan needs | Speculative decoding with n-gram drafts | more tokens per second at the same replies | 66 to 219 tokens per second, but 41 of 100 replies differ and the cause is open, so the change stays off |

A change is *measured* when its effect is timed, *built* when its code is delivered, is not part of the Optimized version of Section 4, and is not yet timed, *built in part* when part of its code is delivered, and *designed* when a design exists and no code is delivered.

---

## 4. Results Summary

Whole episodes come from the Baseline (commit `56bc47b`) and the Optimized version (commit `4f5b348`) on the same 12 test cases, played one at a time in one session on one A100 with the same serving settings. The two versions send the same model requests with the same input tokens in 10 of the 12 cases and take different steps in cases 50 and 57. The server alone is timed on scripted episodes, whose calls are fixed beforehand, on a shared cluster node and on a development tree without and with the first two changes. Two reference policies play the 12 episodes with deterioration, and the 5 episodes without it replay the calls that the CausalDiagnosis agent made in recorded episodes.

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Whole episode, mean of the 12 test cases | 453 s | 249 s | 1.82x faster, 45% less (41% to 50%) | [`results/test_cases_episodes.csv`](results/test_cases_episodes.csv) |
| CausalDiagnosis MCP time per episode, the same 12 test cases | 249 s | 74 s | 3.35x faster, 70% less (63% to 73%) | [`results/test_cases_episodes.csv`](results/test_cases_episodes.csv) |
| GPU busy share of an episode, mean of the same 12 test cases | 34% | 53% | higher, since the GPU waits less for the server | [`results/test_cases_episodes.csv`](results/test_cases_episodes.csv) |
| CausalDiagnosis MCP time, total of 12 scripted episodes with deterioration | 234 s | 67 s | 71% less | [`results/server_timing_episodes.csv`](results/server_timing_episodes.csv) |
| Data copied by the filter, the same 12 episodes | 546 GB | 58 GB | 89% less | [`results/scripted_outputs.csv`](results/scripted_outputs.csv) |
| CausalDiagnosis MCP time, total of 5 episodes without deterioration that replay recorded calls of the agent | 135 s | 96 s | 29% less | [`results/server_timing_runs.csv`](results/server_timing_runs.csv) |
| Server outputs identical to the baseline | reference | 200 of 200 | none differ | [`results/scripted_outputs.csv`](results/scripted_outputs.csv) |
| Generation throughput, n-gram speculative decoding against the plain server | plain server | n-gram drafts | 66 to 219 tokens per second, but 41 of 100 replies differ and the cause is open, so off | [`results/speculative_decoding.csv`](results/speculative_decoding.csv) |

On the 10 test cases that both versions play with the same steps, the mean episode is 43% shorter (39% to 46%).

Every measured number of Sections 3 and 4 is a row of [`results/values.csv`](results/values.csv), which names the table or the formula it comes from, and [`scripts/rebuild_results.py`](scripts/rebuild_results.py) computes them again from the tables. Factors are computed from unrounded seconds.

**Measurement method:** the stage profile divides the wall-clock time of each episode by the timestamps of every model request, tool call, and server start, so the stages sum to the total. The Baseline and the Optimized version play the same 12 test cases one at a time in one session, and a reduction is the percent by which the Optimized mean lies below the Baseline mean, followed by the 95% percentile bootstrap interval of the report over the paired test cases. The server timing plays the same calls to the baseline server and to the server with the first two changes, which entered the repository in commit `d76297f`, the direct successor of the baseline commit. It times each server twice in a balanced order and reports the total server time as the mean of the two runs. On the episodes with deterioration the second run of each server is 10% to 16% shorter than the first, so the scripted reductions are approximate.

**Headline result (one sentence):** On 12 test cases the mean episode falls from 453 s to 249 s, 45% less (41% to 50%), mainly because the CausalDiagnosis MCP no longer repeats earlier work and its time per episode falls by 70%, and on the scripted episodes the first two changes leave 200 of 200 outputs identical.

---

## 5. Repository Structure

```
.
├── README.md                   # this file
├── README_AssetOpsBench.md     # the README of IBM AssetOpsBench, which this fork extends
├── LICENSE                     # Apache License 2.0
├── requirements.txt            # pinned versions, read from CausalDiagnosis/requirements.txt
├── configs/                    # where the configuration of each reported experiment lives
├── scripts/                    # download_dataset.sh, run_baseline.sh, run_optimized.sh, rebuild_results.py, and the scripts of AssetOpsBench
├── src/                        # the agents and MCP servers of AssetOpsBench
├── benchmarks/                 # from AssetOpsBench, as are docs/, examples/, and notebook/
├── results/                    # values.csv, one row per measured number of Sections 3 and 4, and the tables behind them
│   ├── figures/                # the figures of this README
│   └── traces/                 # the per-call trace of one test case in both versions, as JSON and for Perfetto
├── deliverables/               # final report PDF, presentation, and its PDF
└── CausalDiagnosis/            # the code of this project, run as python -m CausalDiagnosis
    ├── README.md               # the developer guide and every command
    ├── requirements.txt        # pinned versions used for the reported results
    ├── scripts/                # time_mcp_server.py and the scripts that the root scripts/ start
    ├── configs/                # the presets of episodes, one per layer of the environment
    ├── datasets/               # the hydraulic rig and the loader of any dataset
    ├── environment/            # the episode engine and its deterministic verifier
    ├── mcp_servers/            # the action server and the diagnosis server (CausalDiagnosis MCP)
    ├── agents/                 # the CausalDiagnosis agent
    ├── frameworks/             # the AssetOpsBench agents, tool servers, and judge
    ├── experiments/            # the episode runner and the run records
    ├── evaluation/             # metrics and result tables
    ├── performance/            # the stage profile and the export to the dashboard
    ├── training/               # fine-tuning and prompt optimization
    └── episode_viewer/         # the episode explorer
```

The Python code of the project is the package `CausalDiagnosis/`. The folder `src/` holds the agents and MCP servers of AssetOpsBench itself.

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/Edward-H26/CausalDiagnosis-HPML.git
cd CausalDiagnosis-HPML
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Requirements:** Python 3.12. The baseline and optimized runs of 6.3 need no GPU. Playing episodes with the language model needs one GPU, and the baseline profile served the model on one NVIDIA A100 80 GB. Every command below runs from the root of the repository.

### 6.2 Data

```bash
bash scripts/download_dataset.sh
```

The dataset is not committed. The script downloads UCI dataset 447 from the UCI Machine Learning Repository (license: CC BY 4.0), checks it, builds the data file of the hydraulic rig, and prints a last line that starts with `DATA_OK`.

### 6.3 Baseline and Optimized Runs

```bash
bash scripts/run_baseline.sh      # the diagnosis server at commit 56bc47b
bash scripts/run_optimized.sh     # the diagnosis server at commit 4f5b348, compared with the baseline
```

The scripts check out the two public commits, let two reference policies play episodes from practice cases without a model, replay each episode, and time the calls to the CausalDiagnosis MCP. Commit `4f5b348` holds the first three server changes of Section 3. The scripted server numbers of Section 4 come from other episodes and from a development tree with the first two changes, so these scripts repeat the comparison on the public commits and do not reproduce those numbers.

### 6.4 Evaluation

One scripted episode through both MCP servers, scored by the deterministic verifier, without a model. The first run also fits the models file of the CausalDiagnosis MCP once (`python -m CausalDiagnosis mcp_servers fit-models` does it alone), and later runs reuse the file:

```bash
python -m CausalDiagnosis experiments run-episodes --config static --agent scripted --seeds 1
```

The CausalDiagnosis agent on the practice cases of the full environment, with the model served on an OpenAI-compatible endpoint:

```bash
python -m CausalDiagnosis experiments run-episodes --config deterioration --agent causal \
  --model granite-3.3-8b-instruct --base-url http://127.0.0.1:30000/v1 --starts development --seeds 1
```

The whole episodes of Section 4, the 12 test cases, come from this command, run at commit `56bc47b` for the Baseline and at commit `4f5b348` for the Optimized version. The tool servers of AssetOpsBench read the CouchDB database that `COUCHDB_URL`, `COUCHDB_USERNAME`, and `COUCHDB_PASSWORD` name, and [`configs/README.md`](configs/README.md) gives the settings of the model server:

```bash
python -m CausalDiagnosis experiments run-episodes --config deterioration --agent causal --servers aob --store couchdb \
  --model granite-3.3-8b-instruct --base-url http://127.0.0.1:30000/v1 --starts sampled --replicate 1 --fraction 0.05 \
  --seeds 3 --first-seed 0
```

### 6.5 Profiling

```bash
python -m CausalDiagnosis performance profile-table RUN_FOLDER --out FOLDER_OUTSIDE_THE_REPOSITORY
```

The command reads the run folders of the episodes and writes the stage profile, one row per episode in `episodes.csv` and one summary per configuration in `cells.json`. The stages are delimited by the requests and calls that the client observes, so the profile needs no sampling profiler.

The numbers and the two figures of this README come from the tables of [`results/`](results/), without a GPU and without the dataset:

```bash
python scripts/rebuild_results.py
```

The command computes the rows of `results/values.csv` again from these tables, draws both figures, and lists the values that the repository records only as numbers.

**Traces:** [`results/traces/test_case_68.json`](results/traces/test_case_68.json) holds the spans of one test case in the Baseline and in the Optimized version, each start of a tool server, language model call, and call to the CausalDiagnosis MCP in seconds from the start of the episode. [`results/traces/test_case_68.perfetto.json`](results/traces/test_case_68.perfetto.json) holds the same spans in the trace event format of Chrome: open https://ui.perfetto.dev, choose *Open trace file*, and select the file, which the page reads without uploading it.

### 6.6 Quickstart: Headline Result

The headline result, the whole episodes of Section 4, needs the model on one GPU, and [`configs/README.md`](configs/README.md) gives every command of that run. The commands below need no GPU. They compare the CausalDiagnosis MCP of the two versions, the public commits `56bc47b` and `4f5b348`, on episodes that two reference policies play from practice cases (about 15 minutes on a machine with 16 virtual CPUs):

```bash
bash scripts/download_dataset.sh
bash scripts/run_baseline.sh
bash scripts/run_optimized.sh
```

The times go to `.mcp_timing/mcp_timing.csv`, and the last line states whether every answer and prediction file of the optimized server is identical to that of the baseline. The scripted server numbers of Section 4 come from other episodes and from a development tree, so this run shows the same comparison and other numbers.

**Checkpoints:** not needed. The agent uses the released weights of [granite-3.3-8b-instruct](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct).

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/causal-diagnosis/causal-diagnosis-dev/reports/--VmlldzoxODQ0Nzg3MQ
- **Platform:** Weights & Biases
- **Run tags:** `python -m CausalDiagnosis performance tracking-export` sends the configuration, the summary, and the per-episode table of finished runs. A saved filter of the project shows four runs by plain name: *Baseline, 12 test cases* and *Optimized, 12 test cases*, the pair of Section 4, and *Baseline, 10 practice cases* and *Optimized, 10 practice cases*, a second check of correctness. Each run carries the tag of its version, `baseline` or `optimized`, and the GPU busy share, memory, and power of its episodes over time. The project optimizes inference and trains no model for these results, so there is no training or validation curve. The scripted server timing, the timing on several cores, and the test of speculative decoding are not on the dashboard, and their numbers are in [`results/`](results/).
- **Report or saved view:** the [W&B report](https://forge.coreweave.com/wandb/causal-diagnosis/causal-diagnosis-dev/reports/--VmlldzoxODQ0Nzg3MQ), which follows the steps of the course workflow from the Baseline to the Optimized version, and the [project page](https://forge.coreweave.com/wandb/causal-diagnosis/causal-diagnosis-dev) with the four runs.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** the same calls go to the baseline server and to the server with the first two changes, and every output is compared. The goal is identical outputs, because a different ranking can send the agent to repair the wrong part, and the tolerance is a difference of 5%. The measured difference is 0%, within the tolerance, and a stricter limit would also pass. All 200 outputs of the scripted episodes, 183 answers of the server and 17 prediction files, are identical, so the agent reads the same text as before. A test of the repository also compares every array of a resumed filter with a replay from the first cycle. Changes that alter what the model reads or writes, such as code mode and one-line plans, cannot keep every output identical. Their check is the outcome of whole episodes from the same cases before and after, scored by the LLM judge of AssetOpsBench (task completion, data retrieval accuracy, and generalized result verification, each the mean of 5 judge calls at temperature 0.3) and by the deterministic verifier. On the 12 test cases of Section 4, each case gets the same diagnosis score in both versions. The agent names the faulty parts in all 12 episodes and the exact condition of every part in 11. In 10 of the 12 cases the two versions make the same tool calls and receive the same outputs, and in cases 50 and 57 they take different steps. In every episode that ends with a part failing (Baseline 9, Optimized 10), the agent ordered no repair. The other episodes reach the step limit (Baseline 3, Optimized 2). On the 10 practice cases, a second set that both versions played under the more detailed task description of guidance level 3 where the test cases use level 2, the episodes make the same tool calls and receive the same judge scores and verifier verdicts.

**Observations:**

- **Copy the sensor data once:** the data that the filter copies fall from 546 GB to 58 GB, 89% less, because a branch of the filter states carries a row index instead of a copy of its arrays.
- **Continue from the last cycle:** with the change above, the server time of the scripted episodes with deterioration falls from 234 s to 67 s, 71% less, and every episode is faster, because a call resumes from a kept filter instead of replaying the cycles of the calls before it. This is prefix caching applied to a program on the CPU.
- **Whole episodes:** on the 12 test cases the mean episode falls from 453 s to 249 s and the server time per episode from 249 s to 74 s. The two versions take different steps only in cases 50 and 57, which is why the mean model time is 169 s in the Baseline and 140 s in the Optimized version, and almost all of this difference comes from the first of these two cases, in which the Optimized version sends fewer model requests. On the other 10 cases the model time is the same in both versions to the whole second.
- **Trade-offs:** the kept filters cost memory, and the server must verify that the earlier evidence is unchanged before it reuses a filter, which adds code on the path that decides correctness. The gain depends on the task: the scripted server time falls by 71% with deterioration and by 29% without it, where the optimized server copies more data than the baseline ([`results/scripted_outputs.csv`](results/scripted_outputs.csv)). A faster server also moves the bottleneck: on the test cases the model takes 140 s of the 249 s of an Optimized episode and the server 74 s, so the remaining designs reduce model turns and tokens.
- **What did not work:** speculative decoding with n-gram drafts raises the generation speed from 66 to 219 tokens per second on 100 replayed requests of the agent, but 41 of the 100 replies differ from those of the plain server. The cause is open, since the plain server itself does not repeat every recorded reply, so speculative decoding stays off.
- **Future work:** With prices, a clock, repair rules, and random wear, the agent names the faulty parts in all of the 12 test cases, and the next goal is the right repair in real time.

![Server time and data copied before and after the first two changes, on scripted episodes of the CausalDiagnosis MCP alone](results/figures/server_before_after.png)

*The 12 scripted episodes with deterioration and the 5 without it. The seconds are the mean of two runs of each server with one standard deviation, and the copied data are one count.*

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [ ] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| [tool] | [what it was used for] | [files or sections] | [how the result was checked] |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the Apache License 2.0. See [`LICENSE`](LICENSE).

```bibtex
@misc{team22026hpml,
  title  = {Causal Diagnosis and Intervention Evaluation for AssetOpsBench: Reducing the Turn-by-Turn MCP Overhead of an Industrial Agent},
  author = {Hu, Qiran and Chen, Peter and Liu, Minghao and Zhuang, Antony W. and Sun, Xinmian},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/Edward-H26/CausalDiagnosis-HPML}
}
```

**Contact:** open a GitHub Issue.
