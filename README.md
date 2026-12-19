# HPML Final Project: Causal Diagnosis and Intervention Evaluation for AssetOpsBench

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

This repository holds the full history of the main branch of [Edward-H26/AssetOpsBench](https://github.com/Edward-H26/AssetOpsBench), a fork of [IBM AssetOpsBench](https://github.com/IBM/AssetOpsBench), with the course files at its root. The code of the project lives in [`CausalDiagnosis/`](CausalDiagnosis/), whose [developer guide](CausalDiagnosis/README.md) holds the architecture and the commands, and Section 2 names what the fork changes outside that folder. The README of AssetOpsBench itself is [`README_AssetOpsBench.md`](README_AssetOpsBench.md).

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

- **Qiran Hu:** Built the repair agent, the CausalDiagnosis MCP, and the verifier, then made the MCP build each sensor model once and reuse a cached state only when its inputs are unchanged. Files: `CausalDiagnosis/agents/Causal_Diagnosis_Agent/`, `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/`, `CausalDiagnosis/environment/Causal_Diagnosis_Environment/verifier/`, `CausalDiagnosis/scripts/`. Workflow steps: *Baseline*, *Form a hypothesis*, *Optimize*, *Re-measure*, *Validate correctness and quality*. Commits: [commits on main](https://github.com/Edward-H26/CausalDiagnosis-HPML/commits/main/?author=Edward-H26).
- **Peter Chen:** Made the agent order repairs only for parts it holds faulty and track them across episodes, wrote the episode trace and its checks, and ran episodes on the cluster. Files: `CausalDiagnosis/agents/Causal_Diagnosis_Agent/plan/`, `CausalDiagnosis/utils/episode_trace.py`, `CausalDiagnosis/experiments/run_verification/`. Workflow steps: *Baseline*, *Validate correctness and quality*.
  <details>
  <summary>Commits on main (18), up to <code>a6161dc</code></summary>

  - `2026-11-22` [`22ce231`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/22ce231da32c52f780dd65e56d008d3663f69c11) Fix the copies of the generated tables in test processes and the notices of a step without a call.
  - `2026-11-22` [`b9b9465`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/b9b946592c5ba22016e916c4f511b625e7d397cb) Fix the causal diagnosis agent's planning on an unusable reply and on a step that changes nothing.
  - `2026-11-22` [`7a90c3b`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/7a90c3b30444016a980be178505b18dad9a5a0ea) Fix the diagnostics server's fits to leave out every block whose readings the episode released.
  - `2026-11-22` [`dd58a2c`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/dd58a2cc759b6d03820676b2f322ef3559bb277e) Fix the tool answers, refusals and string arguments of the two AssetOpsBench reference designs.
  - `2026-11-22` [`8591d6e`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/8591d6e7006fa90ec0ef6a73f0e0e1598fc8d947) Add the cached prompt tokens of every model call to the run records.
  - `2026-11-28` [`a4d9eac`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/a4d9eac9500b4d4776024e61a6069fb0e43fc247) Fix the thinking clock to leave out the waits for calls to servers outside the environment.
  - `2026-11-28` [`07f2d73`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/07f2d73b93ab953ba16c0167ce3dd60ab66a2bcc) Implement the frozen plan interfaces of the general agent in the causal diagnosis agent.
  - `2026-11-28` [`e4f938e`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/e4f938ee3bf00edd12566de9122dbe82a4cffc96) Fix the thinking clock to credit the writes of the episode trace.
  - `2026-11-28` [`35e4c1f`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/35e4c1f430c972445249ce35e72a0db2402da905) Add the work order rule of the causal diagnosis agent to its prompts, plan check and controller.
  - `2026-11-28` [`cd3a469`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/cd3a46930155079861ef0c664f4fff747b588796) Fix the reference designs to keep the same step limits, examples and reply limit with the MCP.
  - `2026-11-28` [`60e0aff`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/60e0aff0c36ebac01a3bc43047d225b70ca82ed7) Add one set of run limits that each reference design builds once and records with its settings.
  - `2026-11-28` [`f0a8d9c`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/f0a8d9cd746aaa17260d2a496849b08ef8c47690) Fix the episode trace to nest its bindings, each with start lines of its own.
  - `2026-11-28` [`9f4653e`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/9f4653e23e77be65957150eac4462e892b534a26) Add the tests that the trace lines among the calls change no check of the run records.
  - `2026-11-28` [`f9b9fe6`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/f9b9fe688d748a73e7c7ecbd37bfdcb3627de47f) Add the checks of the trace spans to the run record checks.
  - `2026-12-12` [`e894cdb`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/e894cdbe92b5b5422767bf453c2cf040cefa7cbb) Implement work order progress across diagnosis episodes.
  - `2026-12-16` [`4054a15`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/4054a155a15ecc5ad13f5a6e229a4031049cbe9d) Add the HPML course README, results and deliverables at the repository root.
  - `2026-12-16` [`5085851`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/508585183e6044826fe73e0ff85ab10fa393018d) Add the trace of one test case and its Perfetto export to the results.
  - `2026-12-16` [`a6161dc`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/a6161dc047e3d2d3d524faadd14a311680da70d6) Add the final report and deck, and the time of each step in the episode explorer.

  </details>

- **Minghao Liu:** Made the CausalDiagnosis MCP faster by copying the sensor data once per cycle and continuing from a cached state, and later let the repair plans share their common start. Files: `CausalDiagnosis/mcp_servers/Causal_Diagnosis_MCP/belief/`. Workflow steps: *Identify the bottleneck*, *Form a hypothesis*, *Optimize*, *Re-measure*.
  <details>
  <summary>Commits on main (5), up to <code>a6161dc</code></summary>

  - `2026-12-06` [`d76297f`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/d76297f7efff30080856cc7c973e3be3af21074f) Implement two steps of the belief replay that change no array of the filter.
  - `2026-12-12` [`6a33ad6`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/6a33ad6ebe7c696befce081ef37b3e66a01465e3) Implement shared belief updates for alternative plans.
  - `2026-12-16` [`4054a15`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/4054a155a15ecc5ad13f5a6e229a4031049cbe9d) Add the HPML course README, results and deliverables at the repository root.
  - `2026-12-16` [`5085851`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/508585183e6044826fe73e0ff85ab10fa393018d) Add the trace of one test case and its Perfetto export to the results.
  - `2026-12-16` [`a6161dc`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/a6161dc047e3d2d3d524faadd14a311680da70d6) Add the final report and deck, and the time of each step in the episode explorer.

  </details>

- **Antony W. Zhuang:** Timed the stages of an episode, set the step prices and starting states, wrote parts of the agent for other datasets, fixed the AssetOpsBench reference agents, ran the preliminary experiment, and measured the pass rate. Files: `CausalDiagnosis/environment/`, `CausalDiagnosis/performance/stage_profile.py`, `CausalDiagnosis/agents/Causal_Diagnosis_Agent_next/`, `CausalDiagnosis/frameworks/AssetOpsBench/`. Workflow steps: *Baseline*, *Measure*, *Explain the result*.
  <details>
  <summary>Commits on main (63), up to <code>a6161dc</code></summary>

  - `2026-11-01` [`35437f3`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/35437f3ad624b3ec24620f37ca7b54e4947648b0) Implement the hydraulic rig gym v2
  - `2026-11-16` [`d70873a`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/d70873a41d8c1b31f8557cab4e9847b1fc1fe89a) Remove the fork's changes and old files from the upstream folders of AssetOpsBench.
  - `2026-11-16` [`dd29120`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/dd291205c2c856c0a6c50971171a7c0dad49b990) Add the CausalDiagnosis package with its import guard and shared utilities.
  - `2026-11-16` [`e702fed`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/e702fedd0fa617dda238477e467d7441db88bf2b) Add the hydraulic rig dataset and the loader that reads any dataset from its asset file.
  - `2026-11-16` [`c910183`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/c910183d1406e4509ef77cb7b66ba2e57c19f9f8) Add the environment with its six layers and the verifier of graded outcomes.
  - `2026-11-16` [`53604bb`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/53604bb522cfeac47a29515136a760879da72f48) Add the layer, token clock and ablation presets, the healthy control and the price tables.
  - `2026-11-16` [`c545f0c`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/c545f0c9abb01afda5a5236ef206cc35cd8ca3be) Add the action server and the CausalDiagnosis MCP with its belief filter and advice rules.
  - `2026-11-16` [`bd5870b`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/bd5870b0597810691525d7361370f8093d59edbe) Add the CausalDiagnosis agent with its situation board, plan check and tool surfaces.
  - `2026-11-16` [`afd4a52`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/afd4a52b9811cb56e5bf95991cc229d010e03d6d) Add the registered table definitions, the episode runners, the run verification and the metrics.
  - `2026-11-16` [`f36422b`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/f36422b0a8ab6863e6af3bdac5082640b8ef49c8) Add the AssetOpsBench framework folder and the declaration through which the core reaches it.
  - `2026-11-16` [`364307e`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/364307e3a14f5362115afee48c78b2c780aaa773) Add the episode viewer.
  - `2026-11-16` [`1d9732e`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/1d9732eddb91e343944370cb8a750a995f77cad9) Add the command table, the README with the map of the folders and the docs pages.
  - `2026-11-17` [`5ffacd2`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/5ffacd279a76a3cf84095dccc616449538e90827) Fix the tests and texts that the reorganization of the tree left behind.
  - `2026-11-17` [`a65ea03`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/a65ea03d20738a2645b7503c11ce3c3132f365c3) Fix the remaining tests and texts of the reorganized tree.
  - `2026-11-18` [`abec684`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/abec68458850870ccc05483296476e9ed979d6f4) Add the plan of the general agent and its task cards to the documentation.
  - `2026-11-18` [`a4ba167`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/a4ba16745b4c39b679480aea5a9f03aa29cda2dd) Add the stage profile of an episode to the performance tools.
  - `2026-11-22` [`22ce231`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/22ce231da32c52f780dd65e56d008d3663f69c11) Fix the copies of the generated tables in test processes and the notices of a step without a call.
  - `2026-11-22` [`eb5e384`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/eb5e3845d4f1737e1131b782840ade6ba0f676bd) Add the answer levels of the diagnostics server and of the asset profile.
  - `2026-11-22` [`b9b9465`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/b9b946592c5ba22016e916c4f511b625e7d397cb) Fix the causal diagnosis agent's planning on an unusable reply and on a step that changes nothing.
  - `2026-11-22` [`7a90c3b`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/7a90c3b30444016a980be178505b18dad9a5a0ea) Fix the diagnostics server's fits to leave out every block whose readings the episode released.
  - `2026-11-22` [`8698986`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/8698986a439b1e5020a274ef3c78e65745808077) Add the frozen interfaces of the general agent with their tests.
  - `2026-11-22` [`dd58a2c`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/dd58a2cc759b6d03820676b2f322ef3559bb277e) Fix the tool answers, refusals and string arguments of the two AssetOpsBench reference designs.
  - `2026-11-22` [`8591d6e`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/8591d6e7006fa90ec0ef6a73f0e0e1598fc8d947) Add the cached prompt tokens of every model call to the run records.
  - `2026-11-22` [`5d56908`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/5d56908834d3d50f659b37b45046e4b1aed0227e) Add the episode explorer to the episode viewer.
  - `2026-11-22` [`0dd77b0`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/0dd77b0a1c0484a1d2018bb6104648b7fc0db942) Add the documentation of the agents, reference designs and policies to the experiment pages.
  - `2026-11-28` [`b1c9a2b`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/b1c9a2b66f0175a58c568418d0c0117fc954179c) Add the design pages of the settled changes with an index of their status, open parts and base.
  - `2026-11-28` [`771eada`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/771eada59a2520edbce505fb64c05e65e0748dc3) Add the IndustryAssetEQA framework with its question answering adapter.
  - `2026-11-28` [`67f3e5c`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/67f3e5c0839fc1a851bcfe16f06657bcd1c62f36) Fix the ranking example of the reference designs to rank the development starts nearest its start.
  - `2026-11-28` [`bafec36`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/bafec36367af957baaca468d980044540a4996bb) Fix the numbers that the MCP examples derive from other examples to be computed from them.
  - `2026-11-28` [`a4d9eac`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/a4d9eac9500b4d4776024e61a6069fb0e43fc247) Fix the thinking clock to leave out the waits for calls to servers outside the environment.
  - `2026-11-28` [`07f2d73`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/07f2d73b93ab953ba16c0167ce3dd60ab66a2bcc) Implement the frozen plan interfaces of the general agent in the causal diagnosis agent.
  - `2026-11-28` [`e4f938e`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/e4f938ee3bf00edd12566de9122dbe82a4cffc96) Fix the thinking clock to credit the writes of the episode trace.
  - `2026-11-28` [`d9809c0`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/d9809c05613b7986e3b4bc3ebf895796cd90546e) Fix the MCP examples of the reference designs to state the clock, horizon and unlisted counts.
  - `2026-11-28` [`b8d9518`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/b8d95182715a9719092bc36a1f608546765c73c0) Fix the reply limit on a row with the MCP to give an action the room that its prompt leaves.
  - `2026-11-28` [`35e4c1f`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/35e4c1f430c972445249ce35e72a0db2402da905) Add the work order rule of the causal diagnosis agent to its prompts, plan check and controller.
  - `2026-11-28` [`1f6459d`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/1f6459dbe0b30dd00520446486e0350b5c09557f) Fix the recorded levels of the public rules to the wait count of the situation board.
  - `2026-11-28` [`cd3a469`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/cd3a46930155079861ef0c664f4fff747b588796) Fix the reference designs to keep the same step limits, examples and reply limit with the MCP.
  - `2026-11-28` [`33931dd`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/33931ddccc0592f09bef909b7614ca5a1b136374) Implement the plan reader and check, working memory and prompt assembler of the general agent.
  - `2026-11-28` [`67074a2`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/67074a2e1a47cd22510b283524fc2692d0c1a80a) Implement the ranking module of the general agent in place of its frozen stub.
  - `2026-11-28` [`4a0add3`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/4a0add3b7b4f735e6bb3b09a3cf428e3f002bd46) Fix the prompt assembler of the general agent to state the requirements of each tool as sentences.
  - `2026-11-28` [`10088a0`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/10088a0cf80795c45cb0da4bb369a2fe522185e6) Fix the expired temporary repair test to judge only episodes where an emergency order took effect.
  - `2026-11-28` [`277e0d2`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/277e0d2a5f4ce83897dd67827151e31b09d31581) Fix the start state seeds to count the start states in rounds, replicate r at the r-th state.
  - `2026-11-28` [`76ef441`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/76ef441d5d2177ea3d4fa9cc51b9aa238631bdbd) Fix the prompt tests of the general agent to check form order, turn headings and kept files.
  - `2026-11-28` [`c09f5b1`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/c09f5b158846bc399012fe08febeebf1ae78ab5a) Fix the Agent-As-Tool completion route to record each call kind from its agent and its stop list.
  - `2026-11-28` [`60e0aff`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/60e0aff0c36ebac01a3bc43047d225b70ca82ed7) Add one set of run limits that each reference design builds once and records with its settings.
  - `2026-11-28` [`0d823a3`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/0d823a36134851b1a50a3cd6bbefdfcfb153fceb) Fix the waits and notices design to tie the step charge to an agent without its own step limit.
  - `2026-11-28` [`f0a8d9c`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/f0a8d9cd746aaa17260d2a496849b08ef8c47690) Fix the episode trace to nest its bindings, each with start lines of its own.
  - `2026-11-28` [`9f4653e`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/9f4653e23e77be65957150eac4462e892b534a26) Add the tests that the trace lines among the calls change no check of the run records.
  - `2026-11-28` [`f9b9fe6`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/f9b9fe688d748a73e7c7ecbd37bfdcb3627de47f) Add the checks of the trace spans to the run record checks.
  - `2026-11-28` [`b6820f3`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/b6820f3ad335cd49e4c550687705b28c83f9ff77) Fix the Gymnasium wrapper to report as the cost of a step only the prices that the step paid.
  - `2026-11-29` [`458c3c7`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/458c3c73fbf0c6ba84e2193471a2258f52336667) Fix comments and docstrings that name old file paths and module names to the current ones.
  - `2026-12-06` [`4387194`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/4387194a0c4ed0014c25d3783766a5fe176f26df) Fix the diagnosis example to show the made-up chiller's diagnosis. (authored)
  - `2026-12-06` [`f0ac83c`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/f0ac83c1c9f9ef52d2e5939f094026139861e038) Add tests that no example shows a diagnosis of the asset.
  - `2026-12-06` [`37a0cb6`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/37a0cb686055da326685aaa5a501d48eac38292c) Fix the ranking examples to show the made-up chiller's rankings. (authored)
  - `2026-12-06` [`74b1e96`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/74b1e962507c0b0364d0c0a4126f7ce35befd250) Add a test that the ranking texts of a run with the MCP are the file's.
  - `2026-12-06` [`5757942`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/5757942c2e459699ac310e3737133e2039c4b9cb) Add the child assets to the refusal of an order on an unknown asset. (authored)
  - `2026-12-12` [`e894cdb`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/e894cdbe92b5b5422767bf453c2cf040cefa7cbb) Implement work order progress across diagnosis episodes.
  - `2026-12-12` [`aadbf19`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/aadbf198eecb25dbb759b4d85e27f634d19525fd) Fix work order refusals for unsupported work types.
  - `2026-12-12` [`b9956f1`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/b9956f1c13f8cb6765749ba2a74c288b022dffc3) Add a separate repair option for the paper agents.
  - `2026-12-12` [`869ce1a`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/869ce1a7bc35434b512176622cf127dbaaa73c82) Add declared maintenance and fault diagnosis episodes.
  - `2026-12-16` [`4054a15`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/4054a155a15ecc5ad13f5a6e229a4031049cbe9d) Add the HPML course README, results and deliverables at the repository root.
  - `2026-12-16` [`5085851`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/508585183e6044826fe73e0ff85ab10fa393018d) Add the trace of one test case and its Perfetto export to the results.
  - `2026-12-16` [`a6161dc`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/a6161dc047e3d2d3d524faadd14a311680da70d6) Add the final report and deck, and the time of each step in the episode explorer.

  </details>

- **Xinmian Sun:** Connected two more benchmarks, IndustryAssetEQA and FaultArena, to the agent for other datasets, and wrote how that agent reads its plan and remembers what it found. Files: `CausalDiagnosis/datasets/`, `CausalDiagnosis/frameworks/IndustryAssetEQA/`, `CausalDiagnosis/frameworks/FaultArena/`. Workflow steps: *Validate correctness and quality*.
  <details>
  <summary>Commits on main (10), up to <code>a6161dc</code></summary>

  - `2026-11-28` [`771eada`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/771eada59a2520edbce505fb64c05e65e0748dc3) Add the IndustryAssetEQA framework with its question answering adapter.
  - `2026-11-28` [`1f6459d`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/1f6459dbe0b30dd00520446486e0350b5c09557f) Fix the recorded levels of the public rules to the wait count of the situation board.
  - `2026-11-28` [`33931dd`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/33931ddccc0592f09bef909b7614ca5a1b136374) Implement the plan reader and check, working memory and prompt assembler of the general agent.
  - `2026-11-28` [`67074a2`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/67074a2e1a47cd22510b283524fc2692d0c1a80a) Implement the ranking module of the general agent in place of its frozen stub.
  - `2026-11-28` [`4a0add3`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/4a0add3b7b4f735e6bb3b09a3cf428e3f002bd46) Fix the prompt assembler of the general agent to state the requirements of each tool as sentences.
  - `2026-12-12` [`e894cdb`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/e894cdbe92b5b5422767bf453c2cf040cefa7cbb) Implement work order progress across diagnosis episodes.
  - `2026-12-12` [`869ce1a`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/869ce1a7bc35434b512176622cf127dbaaa73c82) Add declared maintenance and fault diagnosis episodes.
  - `2026-12-16` [`4054a15`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/4054a155a15ecc5ad13f5a6e229a4031049cbe9d) Add the HPML course README, results and deliverables at the repository root.
  - `2026-12-16` [`5085851`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/508585183e6044826fe73e0ff85ab10fa393018d) Add the trace of one test case and its Perfetto export to the results.
  - `2026-12-16` [`a6161dc`](https://github.com/Edward-H26/CausalDiagnosis-HPML/commit/a6161dc047e3d2d3d524faadd14a311680da70d6) Add the final report and deck, and the time of each step in the episode explorer.

  </details>


Teammates worked on branches of the fork. Each branch was reviewed, and its accepted changes reached main in commits that the teammate authored or that carry the teammate's co-author line.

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

CausalDiagnosis is an industrial gym environment on the tool servers of AssetOpsBench, in which a language-model agent diagnoses the hidden faults of a hydraulic test rig and repairs them through tool calls over the Model Context Protocol (MCP). The project optimizes **inference**, the wall-clock time of one agent episode with one episode in flight on one GPU because the duration of an episode bounds how many evaluation and training episodes a GPU budget allows. The bottleneck is **compute on the CPU**: the CausalDiagnosis MCP takes 55% of a Baseline episode because every MCP call replays the evidence of the episode from its first cycle, while the model and the MCP wait for each other turn by turn.

---

## 2. Model and Setup

- **Model:** granite-3.3-8b-instruct in bfloat16, with a context of 131,072 tokens, at temperature zero
- **Framework:** SGLang 0.5.19 for serving the model, Python 3.12.13, and version 1.26.0 of the MCP package for the environment and its tool servers
- **Dataset:** [Condition monitoring of hydraulic systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems), UCI dataset 447, working cycles of a hydraulic test rig under all 144 combinations of the conditions of a cooler, a valve, a pump, and the accumulators, license CC BY 4.0
  - **Size:** 2205 working cycles of 60 s on 17 sensor channels, in one archive of 77 MB
- **Changes from the upstream implementation:** a fork of [IBM AssetOpsBench](https://github.com/IBM/AssetOpsBench), taken from its main branch at commit `e844f64`. The code of the project is in `CausalDiagnosis/`: the environment with its deterministic verifier, the action server, the CausalDiagnosis MCP, the CausalDiagnosis agent, the experiments, the evaluation, and the stage profile. Two upstream source files are patched. The Plan-Execute executor, `src/agent/plan_execute/executor.py`, starts the server launcher of an episode in an isolated Python process and writes its errors to the log of that episode. The pass rule of the static JSON scorer, `src/evaluation/scorers/static_json.py`, accepts an answer with the right mode and at least one required term. The root also holds the course files, the pinned requirements (`requirements.txt`, `pyproject.toml`, and `uv.lock`), the pre-commit checks with `scripts/check_env_templates.py`, the test settings `conftest.py`, and the license notices `THIRD_PARTY_NOTICES.md`. The README of AssetOpsBench moved to `README_AssetOpsBench.md`
- **Hardware:** the episode profile ran on one Google Cloud a2-ultragpu-1g machine with one NVIDIA A100 80 GB (`A100-SXM4-80GB`), under the NVIDIA driver `580.196.07`, which reports CUDA `13.0`, on the Ubuntu image family `common-cu129-ubuntu-2204-nvidia-580` of the Google Cloud Deep Learning VM, with SGLang from its container image `v0.5.19-cu129`. The timing of the CausalDiagnosis MCP alone ran on a shared cluster node with an Intel Xeon Platinum 8460Y+, two CPUs for the job

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** commit `56bc47b` with the serving settings of Section 2. The Baseline plays the 12 test cases of the full environment (every layer, including deterioration), a 5% sample of the test starts drawn with fixed seeds and played one at a time on one A100, and an episode takes 453 s on average: the CausalDiagnosis MCP 249 s (55%), the language model 169 s (37%), and the server starts 25 s. A test case starts with one or two faulty parts, and a practice case, one of the cases used while building, with three or four.
- **Bottleneck:** compute on the CPU in the CausalDiagnosis MCP. The stage profile (`python -m CausalDiagnosis performance profile-table`) divides each episode by the timestamps of every model request and tool call. The first call to the CausalDiagnosis MCP in a Baseline episode takes 6.5 s on average and the last 25.5 s because every call replays the evidence from the first cycle and, under deterioration, the filter copies its arrays at every branch of the states. In a preliminary experiment, an earlier run of the baseline version on the same test cases on another machine, the CausalDiagnosis MCP takes 9.1, 4.9, 22, 25, and 22 s per episode on the five lower configurations and 217 s with deterioration, so the cost is specific to the layer in which the state of the asset changes at random. The model and the CausalDiagnosis MCP alternate, so each waits while the other works, and the two agents released with AssetOpsBench send 3.6 to 5.2 model requests per tool call where the CausalDiagnosis agent sends 0.5 to 1.4.

![The mean Baseline episode of the 12 test cases by stage, and one of these episodes, in which the model and the CausalDiagnosis MCP take turns](results/figures/baseline_profile.png)

*The mean Baseline episode of the 12 test cases by stage, with one standard deviation over the 12 cases, and one of these episodes over time.*

The shortest Baseline episode takes 252.5 s and the longest 880.8 s.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Under deterioration a random drop in condition changes none of the sensor arrays of a filter state, yet the baseline copies them at every branch | Copy the sensor data once: carry a row index through the branches and copy the arrays once per cycle | far fewer copied bytes at equal arrays | with the next row, CausalDiagnosis MCP time 234 s to 67 s on 12 scripted episodes with deterioration, 71% less, and 546 GB to 58 GB copied, 89% less |
| Every call replays the evidence from the first cycle | Continue from the last cycle: keep the filters of the latest replays and resume when the earlier evidence is unchanged | a call pays only for its new cycles | measured jointly with the row above |
| The CausalDiagnosis MCP rebuilds its sensor model whenever a reading arrives | Build each sensor model once: one sensor model per sequence of recorded blocks, reused until a reading comes from a new block | no rebuild while the readings come from the same blocks. The three changes together were predicted to cut the CausalDiagnosis MCP time by 55% to 80%, a prediction written before the runs for the comparison on the practice cases | measured jointly with the two rows above in the Optimized version of Section 4, which also stops padding each build of the sensor model to a fixed time budget: CausalDiagnosis MCP time per episode 249 s to 74 s on the 12 test cases, 70% less. This change and the end of the padding, measured jointly on 10 practice cases in one session: 11% less CausalDiagnosis MCP time per episode, 95% interval 9% to 13% |
| The forward walks of the candidate repair plans repeat a common start | Share the common start of the repair plans | the common start computed once | CausalDiagnosis MCP time per episode 44.1 s to 18.8 s (2.3x) in a replay of recorded calls to the CausalDiagnosis MCP on an Intel Xeon Platinum 8460Y+, and 2.0x in a replay of the same calls on an AMD EPYC 7443P, with 120 of 120 outputs identical in a further replay ([`results/values.csv`](results/values.csv)) |
| The fits of the sensor model and the replays are independent but run on one core | Several cores: run the fits and replays side by side | the fits and replays run side by side on separate cores | saves 1.3 s to 1.4 s per episode, up to 1.08x, in a replay of recorded calls to the CausalDiagnosis MCP on 8 cores of a cluster node ([`results/several_cores_timing.csv`](results/several_cores_timing.csv)); one repair plan per core saves at most 0.4 s, by a replay with one worker on a laptop ([`results/values.csv`](results/values.csv)) |
| The agent waits for the reply of the model and only then calls the CausalDiagnosis MCP | Asynchronous MCP: rank while the model still writes | the intervals of the model and of the CausalDiagnosis MCP overlap | saves at most 0.95 s per episode, the time of the first ranking in a replay of recorded calls to the CausalDiagnosis MCP ([`results/async_first_ranking.csv`](results/async_first_ranking.csv)) |
| The model writes more tokens than a plan needs | Speculative decoding with n-gram drafts | more tokens per second at the same replies | 66 to 219 tokens per second, but 41 of 100 replies differ, so it stays off |

The Optimized version of Section 4 holds the first three changes, and the numbers of the other changes come from replays of recorded calls.

---

## 4. Results Summary

Whole episodes come from the Baseline (commit `56bc47b`) and the Optimized version (commit `4f5b348`) on the same 12 test cases, played one at a time in one session on one A100 with the same serving settings. The two versions send the same model requests with the same input tokens in 10 of the 12 cases and take different steps in cases 50 and 57. The CausalDiagnosis MCP alone is timed on scripted episodes, whose calls are fixed beforehand, on a shared cluster node and on a development tree without and with the first two changes. Two reference policies play the 12 episodes with deterioration, and the 5 episodes without it replay the calls that the CausalDiagnosis agent made in recorded episodes.

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Whole episode, mean of the 12 test cases | 453 s | 249 s | 1.82x faster, 45% less (41% to 50%) | [`results/test_cases_episodes.csv`](results/test_cases_episodes.csv) |
| Whole episode, median of the same 12 test cases | 382 s | 201 s | 1.90x faster, 47% less | [`results/test_cases_episodes.csv`](results/test_cases_episodes.csv) |
| CausalDiagnosis MCP time per episode, the same 12 test cases | 249 s | 74 s | 3.35x faster, 70% less (63% to 73%) | [`results/test_cases_episodes.csv`](results/test_cases_episodes.csv) |
| GPU busy share of an episode, mean of the same 12 test cases | 34% | 53% | higher, since the GPU waits less for the CausalDiagnosis MCP | [`results/test_cases_episodes.csv`](results/test_cases_episodes.csv) |
| Throughput: output tokens per second of a model request, mean of the same 12 test cases | 65.7 tokens/s | 65.2 tokens/s | about the same, since the model and its serving settings are the same | [`results/test_cases_episodes.csv`](results/test_cases_episodes.csv) |
| Throughput: episodes per GPU hour over the run of the same 12 test cases, without the opening checks | 7.9 | 14.3 | 81% more | [`results/test_cases_jobs.csv`](results/test_cases_jobs.csv) |
| Peak GPU memory: largest reading of each run, the memory pool that the serving engine reserves at its start | 71 GiB | 71 GiB | the same | [`results/test_cases_jobs.csv`](results/test_cases_jobs.csv) |
| Task metric: test cases whose faulty parts the agent names, the same 12 test cases | 12 of 12 | 12 of 12 | the same in every case | [`results/test_cases_outcomes.csv`](results/test_cases_outcomes.csv) |
| Task metric: test cases with the exact condition of every part, the same test cases | 11 of 12 | 11 of 12 | the same in every case | [`results/test_cases_outcomes.csv`](results/test_cases_outcomes.csv) |
| CausalDiagnosis MCP time, total of 12 scripted episodes with deterioration | 234 s | 67 s | 71% less | [`results/server_timing_episodes.csv`](results/server_timing_episodes.csv) |
| Data copied by the filter, the same 12 episodes | 546 GB | 58 GB | 89% less | [`results/scripted_outputs.csv`](results/scripted_outputs.csv) |
| CausalDiagnosis MCP time, total of 5 episodes without deterioration that replay recorded calls of the agent | 135 s | 96 s | 29% less | [`results/server_timing_runs.csv`](results/server_timing_runs.csv) |
| CausalDiagnosis MCP outputs identical to the baseline | reference | 200 of 200 | none differ | [`results/scripted_outputs.csv`](results/scripted_outputs.csv) |
| Generation throughput, n-gram speculative decoding against the plain server | plain server | n-gram drafts | 66 to 219 tokens per second, but 41 of 100 replies differ, so it stays off | [`results/speculative_decoding.csv`](results/speculative_decoding.csv) |

On the 10 test cases that both versions play with the same steps, the mean episode is 1.74x faster, 43% shorter (39% to 46%).

Every measured number of Sections 3 and 4 is a row of [`results/values.csv`](results/values.csv), which names its source. [`scripts/rebuild_results.py`](scripts/rebuild_results.py) computes again every value that comes from a table of `results/` or from a formula over other rows, and lists the remaining ones, which are kept as recorded, such as the seconds of the replay of plan sharing and the length of the opening checks. Factors are computed from unrounded seconds.

**Measurement method:** the stage profile divides the wall-clock time of each episode by the timestamps of every model request, tool call, and server start, so the stages sum to the total. The Baseline and the Optimized version play the same 12 test cases one at a time in one session, and a reduction is the percent by which the Optimized mean lies below the Baseline mean, followed by the 95% percentile bootstrap interval of the report over the paired test cases. The timing of the CausalDiagnosis MCP alone plays the same calls to the baseline CausalDiagnosis MCP and to the CausalDiagnosis MCP with the first two changes, which entered the repository in commit `d76297f`, the direct successor of the baseline commit. It times each of the two twice in a balanced order and reports the total time as the mean of the two runs. On the episodes with deterioration the second run of each is 10% to 16% shorter than the first, so the scripted reductions are approximate. In this session each version plays and times each test case once, and the appendix of the report describes a rerun of the Optimized version in another session. Before the timed episodes of a run, the model server answers the warm-up request that the serving engine sends itself at launch and the 2 model requests of the opening checks, which take 37 to 39 minutes, and no warm-up episode precedes the timed ones. The runner empties the cache of the model server before each episode. The client takes every timestamp when a request or a call returns, and a model request returns only after the GPU has produced its last token, so each timer stops after the GPU work of its request has finished and needs no further synchronization.

**Headline result (one sentence):** On 12 test cases the Optimized version lowers the CausalDiagnosis MCP time per episode by 70% and the mean episode from 453 s to 249 s, 45% less (41% to 50%), a gain to which fewer model requests in one case also contribute, and on the scripted episodes the first two changes leave 200 of 200 outputs identical.

---

## 5. Repository Structure

```
.
├── README.md                   # this file
├── README_AssetOpsBench.md     # the README of IBM AssetOpsBench, which this fork extends
├── LICENSE                     # Apache License 2.0
├── requirements.txt            # pinned versions, read from CausalDiagnosis/requirements.txt
├── configs/                    # the configurations and commands of the experiments of this README
├── scripts/                    # download_dataset.sh, run_baseline.sh, run_optimized.sh, rebuild_results.py, report_numbers.py with report_figures.py and report_roofline.py, and the scripts of AssetOpsBench
├── src/                        # the agents and MCP servers of AssetOpsBench
├── benchmarks/                 # from AssetOpsBench, as are docs/, examples/, and notebook/
├── results/                    # values.csv, one row per measured number of Sections 3 and 4, and the tables behind them
│   ├── figures/                # the figures of this README
│   ├── traces/                 # the per-call trace of one test case in both versions, as JSON and for Perfetto
│   └── report/                 # source records of numbers and figures of the final report
├── report/                     # the LaTeX source of the final report, with its numbers, plot tables, and figures
├── deliverables/               # final report PDF, presentation, and its PDF
└── CausalDiagnosis/            # the code of this project, run as python -m CausalDiagnosis
    ├── README.md               # the developer guide
    ├── requirements.txt        # pinned versions used for the reported results
    ├── scripts/                # time_mcp_server.py and the scripts that the root scripts/ start
    ├── configs/                # the presets of episodes, with one per layer of the environment in layer_presets/
    ├── datasets/               # the hydraulic rig and the loader of any dataset
    ├── environment/            # the episode engine and its deterministic verifier
    ├── mcp_servers/            # the action server and the CausalDiagnosis MCP
    ├── agents/                 # the CausalDiagnosis agent
    ├── frameworks/             # the AssetOpsBench agents, tool servers, and judge
    ├── experiments/            # the episode runner and the run records
    ├── evaluation/             # metrics and result tables
    ├── performance/            # the stage profile and the export to the dashboard
    ├── training/               # fine-tuning and prompt optimization
    ├── utils/                  # shared helpers, among them the episode trace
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

**Requirements:** Python 3.12. The baseline and optimized runs of 6.3 need no GPU. Playing episodes with the language model needs one GPU: the reported runs served the model on one NVIDIA A100 80 GB under the driver `580.196.07`, which reports CUDA `13.0`, with the SGLang image `v0.5.19-cu129`. Every command below runs from the root of the repository.

### 6.2 Data

```bash
bash scripts/download_dataset.sh
```

The dataset is not committed. The script downloads UCI dataset 447 from the UCI Machine Learning Repository (license: CC BY 4.0), checks it, builds the data file of the hydraulic rig, and prints a last line that starts with `DATA_OK`.

### 6.3 Baseline and Optimized Runs

```bash
bash scripts/run_baseline.sh      # the CausalDiagnosis MCP at commit 56bc47b
bash scripts/run_optimized.sh     # the CausalDiagnosis MCP at commit 4f5b348, compared with the baseline
```

The scripts check out the two public commits, let two reference policies play episodes from practice cases without a model, replay each episode, and time the calls to the CausalDiagnosis MCP. Commit `4f5b348` holds the first three changes of Section 3. The scripted numbers of Section 4 come from other episodes and from a development tree with the first two changes, so these scripts repeat the comparison on the public commits and do not reproduce those numbers.

### 6.4 Evaluation

One scripted episode through both MCP servers, scored by the deterministic verifier, without a model. The first run also fits the models file of the CausalDiagnosis MCP once (`python -m CausalDiagnosis mcp_servers fit-models` does it alone), and later runs reuse the file:

```bash
python -m CausalDiagnosis experiments run-episodes --config static --agent scripted --seeds 1
```

The CausalDiagnosis agent on the practice cases of the full environment, with the model served by SGLang as in the Quickstart below, since the runner empties the cache of this server before each episode. The agent stops without `API_KEY`, and this server asks for no key, so any text serves:

```bash
export API_KEY=local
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

The next command computes the numbers of this README that the tables of [`results/`](results/) hold and draws its two figures, without a GPU and without the dataset:

```bash
python scripts/rebuild_results.py
```

The command also lists the values of `results/values.csv` that no table of `results/` holds, which it keeps as recorded.

**Traces:** [`results/traces/test_case_68.json`](results/traces/test_case_68.json) holds the spans of one test case in the Baseline and in the Optimized version, each start of a tool server, language model call, and call to the CausalDiagnosis MCP in seconds from the start of the episode. [`results/traces/test_case_68.perfetto.json`](results/traces/test_case_68.perfetto.json) holds the same spans in the trace event format of Chrome: open https://ui.perfetto.dev, choose *Open trace file*, and select the file, which the page reads without uploading it.

### 6.6 Quickstart: Headline Result

These commands reproduce the headline result of Section 4. The first computes it again from [`results/test_cases_episodes.csv`](results/test_cases_episodes.csv), the recorded episodes of the 12 test cases, without a GPU and without the dataset, in about a second on a laptop CPU, after a first run of about ten seconds in which matplotlib builds its font cache:

```bash
python scripts/rebuild_results.py
```

The headline is in the rows `HEAD_EP_BEFORE`, `HEAD_EP_AFTER`, and `HEAD_EP_CUT` of [`results/values.csv`](results/values.csv), with the ends of its interval, and on the committed tables the command reports `0 changed`.

Playing the 12 test cases again in both versions needs the model on a GPU and the CouchDB database of [`configs/README.md`](configs/README.md), after the environment and the data are prepared on `main` as above. The first three commands download the model, write its chat template, and start the model server in the SGLang image (`uvx` comes with [uv](https://docs.astral.sh/uv/)):

```bash
uvx --from huggingface_hub hf download ibm-granite/granite-3.3-8b-instruct --revision 51dd4bc2ade4059a6bd87649d68aa11e4fb2529b --local-dir MODEL_FOLDER
python -m CausalDiagnosis agents model-adapters MODEL_FOLDER/tokenizer_config.json agent_chat_template.jinja
python -m sglang.launch_server --model-path MODEL_FOLDER --served-model-name granite-3.3-8b-instruct \
  --host 127.0.0.1 --port 30000 --context-length 131072 --dtype bfloat16 --enable-cache-report \
  --chat-template agent_chat_template.jinja
```

The loop then plays the test cases at the Baseline commit and at the Optimized commit and writes the stage profile of each. `RUNS` and `PROFILES` stand for two folders outside the repository:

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

The two recorded runs took 2.3 hours (Baseline) and 1.6 hours (Optimized version) on one A100 80 GB from the start of the job to its end. That time covers the preparation of the SGLang image, the start of the model server, the opening checks of the measurement method of Section 4, and the episodes, which take 1.5 hours and 0.8 hours of it.

The commands below need no GPU. They compare the CausalDiagnosis MCP of the two versions, the public commits `56bc47b` and `4f5b348`, on episodes that two reference policies play from practice cases (about 15 minutes on a machine with 16 virtual CPUs):

```bash
bash scripts/download_dataset.sh
bash scripts/run_baseline.sh
bash scripts/run_optimized.sh
```

The times go to `.mcp_timing/mcp_timing.csv`, and the last line states whether every answer and prediction file of the optimized CausalDiagnosis MCP is identical to that of the baseline. The numbers differ from the scripted ones of Section 4, as 6.3 explains.

**Checkpoints:** not needed. The agent uses the released weights of [granite-3.3-8b-instruct](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct).

### 6.7 Rebuild the Report

The folder [`report/`](report/) holds the LaTeX source of the final report. The first command below writes its numbers to `report/numbers.tex`, the tables that its plots read to `report/data/`, and two figure PDFs, `report/figs/report_fig_timeline.pdf` and `report/figs/report_fig_rank_calls.pdf`, all from [`report/values.json`](report/values.json) and the files that it names, most of them in [`results/report/`](results/report/). The second command compiles the report with a TeX Live installation, which holds the IEEEtran class and pgfplots. On a laptop CPU the first command takes about a second, or about ten seconds when matplotlib still has to build its font cache, and the second a few seconds:

```bash
python scripts/report_numbers.py
cd report && latexmk -pdf Team2_HPML_Final_Report.tex
```

The file `report/values.json` holds the values behind `report/numbers.tex` in one of three forms, and the LaTeX source states a few further numbers itself, such as the context length of the model. A value of the first form is read from a file of the repository, in most cases a file of `results/report/`. The script checks the md5 of the file and stops when the value differs from the value in the report. The values of the roofline model are of this form too: `scripts/report_roofline.py` computes them from the batches in the log of the model server, [`results/report/serving_batches.csv`](results/report/serving_batches.csv), and the published configuration of the model. A value of the second form is a formula over other values. A value of the third form is recorded with a description of its source, and most of these source files are not included. The command prints how many values of each form it handles and how many recorded values each source gives. The repository holds the two figure PDFs of the first command as drawn with matplotlib `3.10.6` and the font Times New Roman. Another installation draws the same data, and its figures can differ slightly in size. No script of the repository draws the other figure PDFs of `report/figs/`.

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/causal-diagnosis/causal-diagnosis-dev/reports/--VmlldzoxODQ0Nzg3MQ
- **Platform:** Weights & Biases
- **Run tags:** `python -m CausalDiagnosis performance tracking-export` sends the configuration, the summary, and the per-episode table of finished runs. The project holds six runs, and its saved filter lists four of them by plain name: *Baseline, 12 test cases* and *Optimized, 12 test cases*, the pair of Section 4, and *Baseline, 10 practice cases* and *Optimized, 10 practice cases*, a second check of correctness. Each of the four carries the tag of its version, `baseline` or `optimized`, and the GPU busy share, memory, and power of its episodes over time. The other two runs belong to the preliminary experiment of Section 3 and carry the tag `earlier-development`. The project optimizes inference and trains no model for these results, so there is no training or validation curve. No hyperparameter sweep ran, since the study holds the model, its sampling at temperature zero, and the serving settings fixed and changes only the code of the CausalDiagnosis MCP. The scripted timing of the CausalDiagnosis MCP, the timing on several cores, and the test of speculative decoding are not on the dashboard, and their numbers are in [`results/`](results/).
- **Report or saved view:** the [W&B report](https://forge.coreweave.com/wandb/causal-diagnosis/causal-diagnosis-dev/reports/--VmlldzoxODQ0Nzg3MQ), which follows the steps of the course workflow from the Baseline to the Optimized version, and the [project page](https://forge.coreweave.com/wandb/causal-diagnosis/causal-diagnosis-dev), whose saved filter lists the four runs.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** the same calls go to the baseline CausalDiagnosis MCP and to the CausalDiagnosis MCP with the first two changes, and every output is compared. The goal is identical outputs, since a different ranking can send the agent to repair the wrong part, and the tolerance is a difference of 5%. The measured difference is 0%, within the tolerance. All 200 outputs of the scripted episodes, 183 answers of the CausalDiagnosis MCP and 17 prediction files, are identical, so the agent reads the same text as before. A test of the repository also compares every array of a resumed filter with a replay from the first cycle. Changes that alter what the model reads or writes, such as code mode, cannot keep every output identical. Their check is the outcome of whole episodes from the same cases before and after, scored by the LLM judge of AssetOpsBench (task completion, data retrieval accuracy, and generalized result verification, each the mean of 5 judge calls at temperature 0.3) and by the deterministic verifier. On the 12 test cases of Section 4, each case gets the same diagnosis score in both versions. The agent names the faulty parts in all 12 episodes and the exact condition of every part in 11. In 10 of the 12 cases the two versions make the same tool calls and receive the same outputs, and in cases 50 and 57 they take different steps. In every episode that ends with a part failing (Baseline 9, Optimized 10), the agent ordered no repair. The other episodes reach the step limit (Baseline 3, Optimized 2). On the base configuration of the environment, without deterioration, the agent passes 12 of 12 test cases with the CausalDiagnosis MCP and 5 of 10 without it, even with a table of the median reading of every channel at every level of every component and a hint from a classifier ([`results/no_mcp_outcomes.csv`](results/no_mcp_outcomes.csv)). The runs without the MCP used commit [`a566db1`](https://github.com/Edward-H26/AssetOpsBench/commit/a566db175c4979b750ab3c54540d104eb161bbb2) of the branch [antony/cd-agent-no-mcp](https://github.com/Edward-H26/AssetOpsBench/tree/antony/cd-agent-no-mcp) of the fork on GitHub. On the 10 practice cases, a second set that both versions played with a more detailed task description, the episodes make the same tool calls and receive the same verifier verdicts and the same judge scores on task completion, data retrieval accuracy, and generalized result verification.

**Observations:**

- **Copy the sensor data once:** the data that the filter copies fall from 546 GB to 58 GB, 89% less, since a branch of the filter states carries a row index instead of a copy of its arrays.
- **Continue from the last cycle:** with the change above, the CausalDiagnosis MCP time of the scripted episodes with deterioration falls from 234 s to 67 s, 71% less, and every episode is faster because a call resumes from a kept filter instead of replaying the cycles of the calls before it. This is prefix caching applied to a program on the CPU.
- **Whole episodes:** on the 12 test cases the mean episode falls from 453 s to 249 s and the CausalDiagnosis MCP time per episode from 249 s to 74 s. The two versions take different steps only in cases 50 and 57, which is why the mean model time is 169 s in the Baseline and 140 s in the Optimized version, and almost all of this difference comes from the first of these two cases, in which the Optimized version sends fewer model requests. On the other 10 cases the model time is the same in both versions to the whole second.
- **Trade-offs:** the kept filters cost memory, and the CausalDiagnosis MCP must verify that the earlier evidence is unchanged before it reuses a filter, which adds code on the path that decides correctness. The gain depends on the task: the scripted CausalDiagnosis MCP time falls by 71% with deterioration and by 29% without it, where the optimized CausalDiagnosis MCP copies more data than the baseline ([`results/scripted_outputs.csv`](results/scripted_outputs.csv)). A faster CausalDiagnosis MCP also moves the bottleneck: on the test cases the model takes 140 s of the 249 s of an Optimized episode and the CausalDiagnosis MCP 74 s, so code mode aims at fewer model turns.
- **What did not work:** speculative decoding with n-gram drafts raises the generation speed from 66 to 219 tokens per second on 100 replayed requests of the agent, but 41 of the 100 replies differ from those of the plain server, so it stays off. The plain server itself does not repeat every recorded reply.
- **Future work:** With prices, a clock, repair rules, and deterioration, the agent names the faulty parts in all of the 12 test cases, and the next goal is the right repair in real time, with a clock that also charges the CausalDiagnosis MCP. The next optimizations address the model: in code mode, one reply carries a short program that calls the tools and branches on their results. Beyond speed, smaller models can be compared on AssetOpsBench with and without the CausalDiagnosis MCP, and two other datasets, MetroPT-3 from a metro train compressor and C-MAPSS from simulated turbofan engines, can test the environment and the CausalDiagnosis MCP on other assets.

![CausalDiagnosis MCP time and data copied before and after the first two changes, on scripted episodes](results/figures/server_before_after.png)

*The 12 scripted episodes with deterioration and the 5 without it. The seconds are the mean of two runs of each version with one standard deviation, and the copied data are one count.*

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

For AI-use disclosure, we utilized Claude Code as debugging assistant through questions to debug environment setup and errors that prevent the code from running. We also used it to improve the grammar and clarity of text that we have already drafted ourselves where the ideas and the conclusions remain our own. It is used on the set up and documentation. We ran the code and confirmed the output matched expectations as well as all the generated results. The tool has no share links and we used it as described above.  By submitting this assignment, we confirm that the analysis, interpretations, and conclusions are my own, and that all AI assistance is disclosed above, including links to every AI conversation used.

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the Apache License 2.0. See [`LICENSE`](LICENSE).

```bibtex
@misc{team22026hpml,
  title  = {CausalDiagnosis: An Industrial Gym Environment for Causal Diagnosis and Intervention Evaluation},
  author = {Hu, Qiran and Chen, Peter and Liu, Minghao and Zhuang, Antony W. and Sun, Xinmian},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/Edward-H26/CausalDiagnosis-HPML}
}
```

**Contact:** open a GitHub Issue.
