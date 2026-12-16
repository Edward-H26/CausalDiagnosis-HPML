# HPML Final Project: Causal Diagnosis and Intervention Evaluation for AssetOpsBench

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

This repository holds the full history of [Edward-H26/AssetOpsBench](https://github.com/Edward-H26/AssetOpsBench), a fork of [IBM AssetOpsBench](https://github.com/IBM/AssetOpsBench), with the course files at its root. Everything the project adds lives in [`CausalDiagnosis/`](CausalDiagnosis/), whose [developer guide](CausalDiagnosis/README.md) holds the architecture and every command. The README of AssetOpsBench itself is [`README_AssetOpsBench.md`](README_AssetOpsBench.md).

---

## Team Information

- **Team ID:** 2
- **Members:**
  - Qiran Hu (qh2332, GitHub: [@Edward-H26](https://github.com/Edward-H26)): CausalDiagnosis agent and CausalDiagnosis MCP server
  - Peter Chen (yc4953, GitHub: [@Yanzhen-CN](https://github.com/Yanzhen-CN)): scaling the agent to more scenarios
  - Minghao Liu (ml5312, GitHub: [@Marekkel](https://github.com/Marekkel)): profiling the MCP server and the faster replay
  - Antony W. Zhuang (az3001, GitHub: [@AntonyZhuang](https://github.com/AntonyZhuang)): environment design, agent training, and fixes to the baseline agents
  - Xinmian Sun (xs2632, GitHub: [@SUNXINMIAN](https://github.com/SUNXINMIAN)): new datasets and benchmarks

### Contribution Statements

- **Qiran Hu:** Built the CausalDiagnosis agent and the CausalDiagnosis MCP server. Files: `CausalDiagnosis/agents/`, `CausalDiagnosis/mcp_servers/`. Workflow steps: *Baseline*, *Optimize*, *Validate correctness and quality*.
- **Peter Chen:** Works on scaling the agent to more scenarios. Files: `CausalDiagnosis/experiments/`, `CausalDiagnosis/configs/`. Workflow steps: *Baseline*, *Validate correctness and quality*.
- **Minghao Liu:** Profiled the MCP server and wrote the faster replay. Files: `CausalDiagnosis/performance/`, `CausalDiagnosis/mcp_servers/`. Workflow steps: *Measure*, *Identify the bottleneck*, *Form a hypothesis*, *Optimize*, *Re-measure*.
- **Antony W. Zhuang:** Designed the environment and works on agent training and on fixes to the baseline agents. Files: `CausalDiagnosis/environment/`, `CausalDiagnosis/training/`, `CausalDiagnosis/frameworks/`. Workflow steps: *Baseline*, *Re-measure*, *Explain the result*.
- **Xinmian Sun:** Works on new datasets and benchmarks. Files: `CausalDiagnosis/datasets/`, `CausalDiagnosis/frameworks/`. Workflow steps: *Validate correctness and quality*, *Explain the result*.

Each member worked on a branch, and every branch was reviewed before it reached main.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/Edward-H26/CausalDiagnosis-HPML |
| Experiment-tracking dashboard (public) | https://forge.coreweave.com/wandb/causal-diagnosis/causal-diagnosis-dev |
| Final report | [`deliverables/Team2_HPML_Final_Report.pdf`](deliverables/Team2_HPML_Final_Report.pdf) |
| Final presentation | [`deliverables/Team2_HPML_Final_Presentation.pptx`](deliverables/Team2_HPML_Final_Presentation.pptx), with its PDF [`deliverables/Team2_HPML_Final_Presentation.pdf`](deliverables/Team2_HPML_Final_Presentation.pdf) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

CausalDiagnosis is an industrial gym environment on the tool servers of AssetOpsBench, in which a language-model agent diagnoses the hidden faults of a hydraulic test rig and repairs them through tool calls over the Model Context Protocol (MCP). The project optimizes **inference**, the wall-clock time of one agent episode with one episode in flight on one GPU, because the duration of an episode bounds how many evaluation and training episodes a GPU budget allows. The bottleneck is **compute on the CPU**: the diagnosis server takes 50% of a baseline episode, because every MCP call replays the evidence of the episode from its first cycle, while the model and the server wait for each other turn by turn.

---

## 2. Model and Setup

- **Model:** granite-3.3-8b-instruct in bfloat16, with a context of 131,072 tokens, at temperature zero
- **Framework:** SGLang 0.5.19 for serving the model, Python 3.12.13, and version 1.26.0 of the MCP package for the environment and its tool servers
- **Dataset:** [Condition monitoring of hydraulic systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems), UCI dataset 447, working cycles of 60 s on 17 sensor channels under all 144 combinations of the conditions of a cooler, a valve, a pump, and the accumulators, license CC BY 4.0
- **Changes from the upstream implementation:** a fork of [IBM AssetOpsBench](https://github.com/IBM/AssetOpsBench). Everything the fork adds is in `CausalDiagnosis/`: the environment with its deterministic verifier, the action server and the diagnosis server (the CausalDiagnosis MCP), the CausalDiagnosis agent, the experiments, the evaluation, and the stage profile
- **Hardware:** the episode profile ran on one Google Cloud a2-ultragpu-1g machine with one NVIDIA A100 80 GB. The server timing ran on a shared cluster node with an Intel Xeon Platinum 8460Y+, two CPUs for the job

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** commit `56bc47b` with the serving settings of Section 2. Over 12 episodes of the full environment (every layer, including deterioration), a 5% sample of the test starts drawn with fixed seeds and played one at a time on one A100, an episode takes 436 s on average (158 s to 830 s): the diagnosis server 217 s (50%), the language model 186 s (43%), the server starts 22 s, and everything else 11 s.
- **Bottleneck:** compute on the CPU in the diagnosis server. The stage profile (`python -m CausalDiagnosis performance profile-table`) divides each episode by the timestamps of every model request and tool call. The server takes 9.1, 4.9, 22, 25, and 22 s per episode on the five lower configurations and 217 s with deterioration. With deterioration the first server call of an episode takes 4 s on average and the last 24 s, because every call replays the evidence from the first cycle and the filter copies its arrays at every branch of the states. The model and the server alternate, so each waits while the other works, and the two agents released with AssetOpsBench send 3.6 to 5.2 model requests per tool call where the CausalDiagnosis agent sends 0.5 to 1.4.

![Baseline profile: the mean episode by stage, and one episode in which the model and the server take turns](results/figures/baseline_profile.png)

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Under deterioration a random drop in condition changes none of the sensor arrays of a filter state, yet the baseline copies them at every branch | Copy the sensor data once: carry a row index through the branches and copy the arrays once per cycle | far fewer copied bytes at equal arrays | with the next row, server time 234 s to 67 s on 12 scripted episodes with deterioration, about 3.5x, and 546 GB to 58 GB copied, 9.4x fewer (preliminary) |
| Every call replays the evidence from the first cycle | Continue from the last cycle: keep the filters of the latest replays and resume when the earlier evidence is unchanged | a call pays only for its new cycles | measured jointly with the row above |
| The server rebuilds its sensor model whenever a reading arrives | Build the sensor model once per sequence of recorded blocks | no rebuild between readings | built, to be measured |
| The forward walks of the candidate repair plans repeat a common start | Share the common start of the repair plans | the common start computed once | built, to be measured |
| Storing a prediction rewrites the stored ones | Store predictions without rewriting them | no rewrite per prediction | built, to be measured |
| The fits of the sensor model and the replays are independent but run on one core | Several cores: run the fits and replays side by side in worker processes | the fits and replays run side by side on separate cores | designed; a draft of the worker pool saves 1.3 s to 1.4 s on average per episode, timed on 8 cores of a cluster node on an earlier tree; one repair plan per core saves at most 0.4 s on average per episode, from a replay on one worker |
| The controller waits for the reply of the model and only then calls the diagnosis server | Asynchronous MCP: rank while the model still writes | the model and the server intervals overlap | designed; saves at most 0.95 s on average per episode, from the first ranking of recorded episodes, and only when a ranking falls in the same turn as the orientation request with which the model opens a planning turn |
| The sensor reads of one turn are independent but go one after another | Parallel calls: send the reads of a turn at once and await them jointly | the reads of a turn are awaited jointly | designed, to be measured |
| A plan of several steps stops at the first result that requires a decision, and the model writes again | Code mode: one reply carries a short program that calls the tools and branches on their results | one model request covers the decisions the program encodes | built in part, to be measured |
| The model writes more tokens than a plan needs | One-line plans | fewer tokens per plan | designed, to be measured |
| The model writes more tokens than a plan needs | Speculative decoding with n-gram drafts | more tokens per second at the same replies | 3.3x tokens per second, but 41 of 100 replies differ, so the change stays off |

A change is *measured* when its effect is timed, *built* when its code is delivered and not yet timed, *built in part* when part of its code is delivered, and *designed* when a design exists and no code is delivered.

---

## 4. Results Summary

All numbers are preliminary: the server timing ran on a development tree on a shared cluster node and covers the first two changes only, and whole episodes are not yet timed again.

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Diagnosis server time, total of 12 scripted episodes with deterioration | 234 s | 67 s | about 3.5x faster | [`results/server_timing_episodes.csv`](results/server_timing_episodes.csv) |
| Data copied by the filter, the same 12 episodes | 546 GB | 58 GB | 9.4x fewer | [`results/values.csv`](results/values.csv), GB_B and GB_O |
| Diagnosis server time, total of 5 scripted episodes without deterioration | 135 s | 96 s | about 1.4x faster | [`results/server_timing_runs.csv`](results/server_timing_runs.csv) |
| Server outputs identical to the baseline | reference | 200 of 200 | none differ | [`results/values.csv`](results/values.csv), OUT_ANS and OUT_PRED |
| Generation throughput, n-gram speculative decoding against the plain server | plain server | n-gram drafts | 3.3x tokens per second, but 41 of 100 replies differ, so off | [`results/values.csv`](results/values.csv), SPEC_X and SPEC_DIFF |

Every measured number of Sections 3 and 4 is a row of [`results/values.csv`](results/values.csv), which names the table or the formula it comes from.

**Measurement method:** the baseline profile plays 12 episodes one at a time and divides the wall-clock time of each by the timestamps of every model request, tool call, and server start, so the stages sum to the total. The server timing plays the same calls to the baseline server and to the server with the first two changes which entered the repository in commit `d76297f`, the direct successor of the baseline commit. It times each server twice in a balanced order and reports the total server time as the mean of the two runs. On the episodes with deterioration the second run of each server is 10% to 16% shorter than the first, so the factors are approximate.

**Headline result (one sentence):** Removing two kinds of repeated work makes the diagnosis server about 3.5x faster on 12 scripted episodes with deterioration (234 s to 67 s of server time), with 200 of 200 server outputs byte-identical, in preliminary measurements on a shared cluster node.

---

## 5. Repository Structure

```
.
├── README.md                   # this file
├── README_AssetOpsBench.md     # the README of IBM AssetOpsBench, which this fork extends
├── LICENSE                     # Apache License 2.0
├── requirements.txt            # pinned versions, read from CausalDiagnosis/requirements.txt
├── configs/                    # where the configuration of each reported experiment lives
├── scripts/                    # download_dataset.sh, run_baseline.sh, run_optimized.sh, and the scripts of AssetOpsBench
├── src/                        # the agents and MCP servers of AssetOpsBench
├── results/                    # values.csv, one row per measured number of Sections 3 and 4, and the tables behind them
│   └── figures/                # the figures of this README
├── deliverables/               # final report PDF, presentation and its PDF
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
bash scripts/run_optimized.sh     # the diagnosis server at commit 4f5b348, compared byte by byte with the baseline
```

The scripts check out the two public commits, let two reference policies play episodes from development starts without a model, replay each episode, and time the calls to the diagnosis server. Commit `4f5b348` holds the first three server changes of Section 3. The preliminary numbers of Section 4 come from a development tree with the first two changes, so these scripts rerun the same measurement on the public commits and do not reproduce those numbers exactly.

### 6.4 Evaluation

One scripted episode through both MCP servers, scored by the deterministic verifier, without a model. The first run also fits the models file of the CausalDiagnosis MCP once (`python -m CausalDiagnosis mcp_servers fit-models` does it alone), and later runs reuse the file:

```bash
python -m CausalDiagnosis experiments run-episodes --config static --agent scripted --seeds 1
```

The CausalDiagnosis agent on the development starts of the full environment, with the model served on an OpenAI-compatible endpoint:

```bash
python -m CausalDiagnosis experiments run-episodes --config deterioration --agent causal \
  --model granite-3.3-8b-instruct --base-url http://127.0.0.1:30000/v1 --starts development --seeds 1
```

### 6.5 Profiling

```bash
python -m CausalDiagnosis performance profile-table RUN_FOLDER --out FOLDER_OUTSIDE_THE_REPOSITORY
```

The command reads the run folders of the episodes and writes the stage profile, one row per episode in `episodes.csv` and one summary per configuration in `cells.json`. The stages are delimited by the requests and calls that the client observes, so the profile needs no sampling profiler.

### 6.6 Quickstart: Headline Result

These commands rerun the measurement of the headline result on the public commits `56bc47b` and `4f5b348` (about 15 minutes on a machine with 16 virtual CPUs):

```bash
bash scripts/download_dataset.sh
bash scripts/run_baseline.sh
bash scripts/run_optimized.sh
```

The times go to `.mcp_timing/mcp_timing.csv`, and the last line, which starts with `Answers byte-identical`, gives the byte comparison of every answer and prediction file. The numbers of Section 4 come from a development tree, so this run does not reproduce them exactly.

**Checkpoints:** not needed. The agent uses the released weights of [granite-3.3-8b-instruct](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct).

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/causal-diagnosis/causal-diagnosis-dev
- **Platform:** Weights & Biases
- **Run tags:** `python -m CausalDiagnosis performance tracking-export` sends the configuration, the summary, and the per-episode table of every finished run, and tags each run with its kind and its commit. The dashboard holds the baseline runs, tagged `commit:56bc47bfd397`; the optimized runs follow. A file of roles (`--roles`) adds the role tags `baseline` and `optimized`.
- **Report or saved view:** the [runs table](https://forge.coreweave.com/wandb/causal-diagnosis/causal-diagnosis-dev/table) of the project. A saved view that compares the baseline and optimized runs follows with the optimized runs.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** the same calls go to the baseline server and to the optimized server, and every output is compared byte for byte. The tolerance is zero, because a different ranking can send the agent to repair the wrong component. All 200 outputs of the scripted episodes, 183 answers of the server and 17 prediction files, are identical, so the agent reads the same text as before. A test of the repository also compares every array of a resumed filter with a replay from the first cycle. Changes that alter what the model reads or writes, such as code mode and one-line plans, cannot be byte-identical. Their check is the outcome of whole episodes from the same starts before and after, scored by the LLM judge of AssetOpsBench (task completion, data retrieval accuracy, and generalized result verification, each the mean of 5 judge calls at temperature 0.3) and by the deterministic verifier. The comparison on whole episodes is not yet run.

**Observations:**

- **Copy the sensor data once:** the data that the filter copies fall from 546 GB to 58 GB, 9.4x fewer, because a branch of the filter states carries a row index instead of a copy of its arrays.
- **Continue from the last cycle:** with the change above, the server time of the scripted episodes with deterioration falls from 234 s to 67 s, and every episode is faster, by 1.6x to 4.2x, because a call resumes from a kept filter instead of replaying the cycles of the calls before it. This is prefix caching applied to a program on the CPU.
- **Trade-offs:** the kept filters cost memory, and the server must verify that the earlier evidence is unchanged before it reuses a filter, which adds code on the path that decides correctness. The gain depends on the task, about 3.5x with deterioration and about 1.4x without it. A faster server also moves the bottleneck: in an estimate that divides the 217 s of the server in a baseline episode by the 3.5x speedup, the model becomes the largest stage with 186 s of the 281 s, so the remaining designs reduce model turns and tokens.
- **What did not work:** speculative decoding with n-gram drafts raises the generation speed by 3.3x in tokens per second on 100 replayed requests of the agent, but 41 of the 100 replies differ from those of the plain server, so it fails the validation and stays off.

![Server time and data copied before and after the first two changes, on scripted episodes of the diagnosis server alone (preliminary)](results/figures/server_before_after.png)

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
