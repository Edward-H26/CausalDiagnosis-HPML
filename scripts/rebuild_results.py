"""Rebuild the numbers and the figures of the course README from the tables of results/.

    python scripts/rebuild_results.py

results/values.csv: a row whose source is a table of results/ is computed again from that table, and a row whose source is a formula
from the rows that the formula names. Every other row holds a value that no table of results/ holds, so it keeps its value, and the
script prints it with its source. On unchanged tables the new file equals the old one.

results/figures/: baseline_profile.png and server_before_after.png, drawn from the same tables, values.csv, and one trace."""
import csv
import json
import re
import sys
from math import fsum
from pathlib import Path
from statistics import fmean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
TRACE = RESULTS / "traces" / "test_case_68.json"
# the percentile bootstrap of the report over paired cases
RESAMPLES, SEED, LEVEL = 10_000, 0, 0.95

# red: the GPU waits for the CausalDiagnosis MCP, blue: the language model and the changed server, gray: the rest and the baseline server
RED, BLUE, GRAY, LIGHT, BEFORE, INK, MUTED = "#DA1E28", "#0F62FE", "#8D8D8D", "#C6C6C6", "#A8A8A8", "#161616", "#525252"
ERROR_BAR = {"ecolor": INK, "elinewidth": 1.2, "capsize": 4}


def table(name):
    with open(RESULTS / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def column(rows, name, **match):
    """The numbers of one column over the rows whose other columns equal match."""
    return np.array([float(r[name]) for r in rows if all(r[k] == v for k, v in match.items())])


def cut(before, after):
    """Percent by which after lies below before."""
    return 100 - after / before * 100


def cut_interval(before, after):
    """Both ends of the bootstrap interval of the cut between two means. One draw of the cases serves both versions."""
    draws = np.random.default_rng(SEED).integers(0, len(before), size=(RESAMPLES, len(before)))
    tail = (1 - LEVEL) / 2 * 100
    return np.percentile(cut(before[draws].mean(axis=1), after[draws].mean(axis=1)), [tail, 100 - tail])


def values_from_tables():
    """{name: value} of the rows of values.csv whose source is a table of results/."""
    values = {}
    by_preset = table("baseline_by_configuration.csv")
    for i, preset in enumerate(dict.fromkeys(r["configuration"] for r in by_preset), 1):
        values[f"P{i}_B"] = round(fmean(column(by_preset, "diagnosis_server_s", configuration=preset)), 1)

    # like the means above, the totals of the scripted episodes are recorded at one decimal, and the percents read the recorded totals
    scripted, runs, outputs = table("server_timing_episodes.csv"), table("server_timing_runs.csv"), table("scripted_outputs.csv")
    shorter = []
    for side, server in (("B", "baseline"), ("O", "optimized")):
        values[f"SRV12_{side}"] = round(fmean(sum(column(scripted, f"{server}_run_{n}_s")) for n in (1, 2)), 1)
        values[f"NW_{side}"] = round(fmean(column(runs, "server_s", setting="no deterioration", server=server)), 1)
        copied = sum(column(outputs, f"{server}_copied_gb", setting="deterioration"))
        values[f"GB_{side}"] = f"{copied:.1f}".removesuffix(".0")
        first, second = column(runs, "server_s", setting="deterioration", server=server)
        shorter.append(100 * (first - second) / first)
    values["RUN2_SHORTER_MIN"], values["RUN2_SHORTER_MAX"] = min(shorter), max(shorter)
    values["N_SCRIPTED"] = len(scripted)
    values["N_NOWEAR"] = int(column(runs, "episodes", setting="no deterioration")[0])
    values["OUT_ANS"], values["OUT_PRED"] = (int(sum(column(outputs, f"identical_{kind}"))) for kind in ("answers", "prediction_files"))

    requests = table("requests_per_tool_call.csv")
    for key, agents in (("IBM", ("plan_execute", "agent_as_tool")), ("OURS", ("causal",))):
        ratios = [int(r["model_requests"]) / int(r["tool_calls"]) for r in requests if r["agent"] in agents]
        values[f"{key}_REQ_MIN"], values[f"{key}_REQ_MAX"] = min(ratios), max(ratios)

    replies = table("speculative_decoding.csv")
    for key, server in (("PLAIN", "plain"), ("SPEC", "ngram")):
        values[f"{key}_TPS"] = round(sum(column(replies, f"{server}_tokens")) / sum(column(replies, f"{server}_s")))
    values["SPEC_N"], values["SPEC_SAME"] = len(replies), int(sum(column(replies, "same_reply")))

    episodes = table("test_cases_episodes.csv")
    baseline, optimized = ([r for r in episodes if r["version"] == version] for version in ("Baseline", "Optimized"))
    assert [r["case"] for r in baseline] == [r["case"] for r in optimized], "test_cases_episodes.csv lists the cases of the two versions in one order"
    values["HEAD_EP_N"] = len(baseline)
    for key, name in (("EP", "total_s"), ("SRV", "diagnosis_server_s")):
        before, after = column(baseline, name), column(optimized, name)
        values[f"HEAD_{key}_BEFORE"] = values[f"PAIR_{key}_BEFORE"] = before.mean()
        values[f"HEAD_{key}_AFTER"] = after.mean()
        values[f"HEAD_{key}_CUT"] = cut(before.mean(), after.mean())
        values[f"HEAD_{key}_CUT_LO"], values[f"HEAD_{key}_CUT_HI"] = cut_interval(before, after)
    for side, rows in (("BEFORE", baseline), ("AFTER", optimized)):
        for key, name in (("LLM", "model_s"), ("START", "server_starts_s"), ("GPU_BUSY", "gpu_busy_percent")):
            values[f"PAIR_{key}_{side}"] = fmean(column(rows, name))
    values["PAIR_EP_MIN_BEFORE"], values["PAIR_EP_MAX_BEFORE"] = min(column(baseline, "total_s")), max(column(baseline, "total_s"))
    differ = [b["case"] for b, o in zip(baseline, optimized) if (b["model_requests"], b["input_tokens"]) != (o["model_requests"], o["input_tokens"])]
    values["HEAD_EP_SAME"] = len(baseline) - len(differ)
    before, after = (column([r for r in rows if r["case"] not in differ], "total_s") for rows in (baseline, optimized))
    values["PAIR_SAME_EP_BEFORE"], values["PAIR_SAME_EP_AFTER"] = before.mean(), after.mean()
    values["SENS_EP_CUT"] = cut(before.mean(), after.mean())
    values["SENS_EP_CUT_LO"], values["SENS_EP_CUT_HI"] = cut_interval(before, after)
    values["HEAD_EP_DIFF_STARTS"] = " and ".join(differ)
    values |= {f"HEAD_EP_DIFF_START_{n}": case for n, case in enumerate(differ, 1)}
    outcomes = table("test_cases_outcomes.csv")
    values["HEAD_EP_SAME_CALLS"] = int(sum(column(outcomes, "same_calls_and_outputs")))
    for side, version in (("BEFORE", "baseline"), ("AFTER", "optimized")):
        ends = [r[f"{version}_end"] for r in outcomes]
        values[f"PAIR_END_FAILURE_{side}"], values[f"PAIR_END_STEPS_{side}"] = ends.count("failure"), ends.count("max_steps")
        for key, check in (("FAULTSET", "faulty_parts"), ("DIAG", "diagnosis")):
            values[f"PAIR_{key}_RIGHT_{side}"] = int(sum(column(outcomes, f"{version}_{check}_right")))
    calls = table("test_cases_server_calls.csv")
    values["PAIR_CALL1_BEFORE"], values["PAIR_CALLN_BEFORE"] = fmean(column(calls, "first_call_s")), fmean(column(calls, "last_call_s"))
    jobs = {r["version"]: r for r in table("test_cases_jobs.csv")}
    for side, version, rows in (("BEFORE", "Baseline", baseline), ("AFTER", "Optimized", optimized)):
        job = jobs[version]
        values[f"PAIR_OUT_TPS_{side}"] = fmean(column(rows, "output_tokens_per_second"))
        values[f"PAIR_EP_PER_GPU_HOUR_{side}"] = 3600 * int(job["episodes_in_window"]) / int(job["window_s"])
        values[f"PAIR_GPU_MEM_GB_{side}"] = int(job["gpu_memory_max_mib"]) / 1024
        values[f"TEST_EP_MEDIAN_{side}"] = median(column(rows, "total_s"))
        values[f"TEST_JOB_HOURS_{side}"] = int(job["job_s"]) / 3600
        values[f"TEST_EPISODES_HOURS_{side}"] = fsum(column(rows, "total_s")) / 3600
    sensor_model = table("sensor_model_timing.csv")
    without, with_change = column(sensor_model, "without_change_s"), column(sensor_model, "with_change_s")
    values["ABL_MODEL_ONCE_N"] = len(sensor_model)
    values["ABL_MODEL_ONCE_CUT"] = cut(without.mean(), with_change.mean())
    values["ABL_MODEL_ONCE_CUT_LO"], values["ABL_MODEL_ONCE_CUT_HI"] = cut_interval(without, with_change)
    no_mcp = table("no_mcp_outcomes.csv")
    for key, setting in (("MCP", "with the CausalDiagnosis MCP"), ("HINT", "without it, reference table and classifier hint")):
        passed = column(no_mcp, "passed", setting=setting)
        values[f"AZ_{key}_N"], values[f"AZ_{key}_PASS"] = len(passed), int(sum(passed))

    values["ASYNC_MAX_S"] = max(column(table("async_first_ranking.csv"), "first_ranking_s"))
    one_worker, *pool = [(int(r["threads"]), fmean((float(r["run_1_s"]), float(r["run_2_s"])))) for r in table("several_cores_timing.csv")]
    fewer, more = sorted(sorted(pool, key=lambda setting: setting[1])[:2])  # the two fastest settings of the worker pool
    values["CORES_BASE_S"], values["CORES_THR_LO_S"], values["CORES_THR_HI_S"] = one_worker[1], fewer[1], more[1]
    values["CORES_N"] = len(table("baseline_episodes.csv"))  # the timing replays the episodes of the preliminary experiment
    return values


def rebuild_values():
    """Write values.csv again and return its rows by name."""
    rows, values, kept, changed = table("values.csv"), values_from_tables(), [], []
    tables = {path.name for path in RESULTS.glob("*.csv")}
    text = {r["name"]: str(values.get(r["name"], r["value"])) for r in rows}
    for r in rows:
        name, source = r["name"], r["source"]
        operands = set(re.findall(r"[A-Za-z_]\w*", source))
        if name not in values and operands <= text.keys():
            text[name] = str(eval(source, {"__builtins__": {}}, {o: json.loads(text[o]) for o in operands}))
        elif name not in values:
            if source.split(",")[0] in tables:
                sys.exit(f"{name}: its source is {source.split(',')[0]}, and values_from_tables has no rule for it")
            kept.append(r)
        # shown keeps its count of decimals, and it is empty in a row that only a formula reads
        decimals = len(r["shown"].partition(".")[2])
        shown = r["shown"] and (text[name] if r["unit"] == "text" else f"{json.loads(text[name]):.{decimals}f}")
        if (text[name], shown) != (r["value"], r["shown"]):
            changed.append(f"{name}: {r['value']} to {text[name]}")
        r["value"], r["shown"] = text[name], shown
    with open(RESULTS / "values.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(f"values.csv: {len(rows) - len(kept)} of {len(rows)} values computed again, {len(changed)} changed", *changed, sep="\n  ")
    print(f"{len(kept)} values kept as recorded, since no table of results/ holds them:")
    print(*(f"  {r['name']} {r['value']}: {r['source']}" for r in kept), sep="\n")
    return {r["name"]: r for r in rows}


def heading(ax, title, note):
    """A bold title with a second line in gray at the upper left corner of a panel."""
    ax.set_title(title + "\n", loc="left", fontsize=12, fontweight="bold")
    ax.text(0, 1.03, note, transform=ax.transAxes, color=MUTED, fontsize=9.5)


def baseline_profile():
    """The stages of a Baseline episode, as the mean of the test cases at the left and over the time of one test case at the right."""
    episodes = [r for r in table("test_cases_episodes.csv") if r["version"] == "Baseline"]
    trace = json.loads(TRACE.read_text(encoding="utf-8"))
    episode = next(v for v in trace["versions"] if v["version"] == "Baseline")
    total, server, model, starts = (column(episodes, name) for name in ("total_s", "diagnosis_server_s", "model_s", "server_starts_s"))
    stages = [("CausalDiagnosis MCP\non the CPU", server, RED, "diagnosis"),
              ("language model on the GPU", model, BLUE, "model"),
              ("starts of the tool servers", starts, GRAY, "server_start"),
              ("agent steps and other tools", total - server - model - starts, LIGHT, None)]
    # the trace holds one span per start and call in the order of time, and the time between two spans goes to the agent steps and other tools
    spans = episode["spans"]
    between = zip([0] + [s["end"] for s in spans], [s["start"] for s in spans] + [episode["episode_seconds"]])

    fig, (mean, one) = plt.subplots(1, 2, figsize=(12, 3.9), width_ratios=(1, 1.3), sharey=True, layout="constrained")
    for y, (_, seconds, color, kind) in enumerate(stages):
        sd = seconds.std(ddof=1)
        mean.barh(y, seconds.mean(), height=0.56, color=color, xerr=sd, error_kw=ERROR_BAR)
        mean.annotate(f"{seconds.mean():.0f} s, {100 * seconds.mean() / total.mean():.0f}%", (seconds.mean() + sd, y), xytext=(8, 0),
                      textcoords="offset points", va="center", fontweight="bold")
        blocks = [(s["start"], s["end"]) for s in spans if s["kind"] == kind] if kind else between
        one.broken_barh([(start, end - start) for start, end in blocks], (y - 0.28, 0.56), facecolors=color, edgecolors="white" if kind else color,
                        linewidth=0.7)
    mean.set_yticks(range(len(stages)), [label for label, *_ in stages])
    mean.invert_yaxis()
    mean.margins(x=0.34)  # room for the labels at the right of the bars
    mean.set(xlabel="seconds per episode, mean and standard deviation")
    one.set(xlim=(0, episode["episode_seconds"]), xlabel="seconds since the start of the episode")
    one.tick_params(axis="y", length=0)
    heading(mean, "Mean Baseline episode", f"{len(episodes)} test cases, {total.mean():.0f} s per episode")
    heading(one, f"One of these episodes over time, test case {trace['case']}",
            f"{episode['episode_seconds']:.0f} s, the model and the CausalDiagnosis MCP take turns")
    fig.savefig(RESULTS / "figures" / "baseline_profile.png")


def server_before_after(rows):
    """The scripted episodes before and after the first two changes of the CausalDiagnosis MCP: its seconds and the bytes that it copies."""
    runs = table("server_timing_runs.csv")
    seconds = "total seconds, mean and standard deviation"
    panels = [("SRV12", "CausalDiagnosis MCP time", f"{rows['N_SCRIPTED']['shown']} scripted episodes with deterioration, 2 runs", "s", seconds, "deterioration"),
              ("GB", "Array data copied", "the same episodes, one count", "GB", "gigabytes", None),
              ("NW", "CausalDiagnosis MCP time", f"{rows['N_NOWEAR']['shown']} scripted episodes without deterioration, 2 runs", "s", seconds, "no deterioration")]
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 4.3), layout="constrained")
    for ax, (key, title, episodes, unit, ylabel, setting) in zip(axes, panels):
        for x, (side, server, color) in enumerate((("B", "baseline", BEFORE), ("O", "optimized", BLUE))):
            row = rows[f"{key}_{side}"]
            height = float(row["value"])
            sd = column(runs, "server_s", setting=setting, server=server).std(ddof=1) if setting else 0
            ax.bar(x, height, width=0.56, color=color, yerr=sd or None, error_kw=ERROR_BAR)
            ax.annotate(f"{row['shown']} {unit}", (x, height + sd), xytext=(0, 5), textcoords="offset points", ha="center", fontweight="bold")
        ax.set_xticks([0, 1], ["baseline", "with the first\ntwo changes"])
        ax.set(xlim=(-0.6, 1.6), ylabel=ylabel)
        ax.margins(y=0.14)
        heading(ax, f"{title}, {rows[f'{key}_CUT']['shown']}% less", episodes)
    fig.savefig(RESULTS / "figures" / "server_before_after.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED, "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
    rows = rebuild_values()
    baseline_profile()
    server_before_after(rows)
