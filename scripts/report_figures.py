"""The two PDF figures of the report that show the episode spans of the test cases: report_fig_rank_calls.pdf, the seconds of every call
of the ranking tool against the machine cycle reached at the call, and report_fig_timeline.pdf, one test case as two lanes per version,
"GPU busy" with the model requests and "GPU waits" with the rest of the episode by its cause. Each is a vector PDF one IEEE column wide.
scripts/report_numbers.py calls draw(); the data files and their md5 are named in the "figures" entry of report/values.json."""
import hashlib
import json
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

COLUMN_PT = 252.0  # \columnwidth of the IEEEtran conference class in TeX points
TEX_PT_PER_IN = 72.27  # TeX points per inch, so the figure is included at scale 1
FONT_PT = 8  # \footnotesize of the 10 pt IEEEtran body
LINE_W = 0.6  # pt; axis lines and the mark outline
SEPARATOR_W = 0.2  # pt; the white edge between two adjacent blocks
EDGE_PAD = 0.01  # inches of white kept around the content when the figure is cut to its height
# the colors of the report and the slides
GPU_WORK, GPU_WAIT, SERVER_START, OTHER, BASELINE, TEXT = "#0F62FE", "#DA1E28", "#8D8D8D", "#C6C6C6", "#A8A8A8", "#161616"
VERSIONS = ("baseline", "optimized")
TIMELINE_COLOR = {"server_start": SERVER_START, "model": GPU_WORK, "diagnosis": GPU_WAIT, "other": OTHER}
LANES = ("GPU busy", "GPU waits")
LEGEND = [("server_start", "server start"), ("other", "agent steps and other tools"), ("model", "language model (GPU)"),
          ("diagnosis", "CausalDiagnosis MCP (CPU)")]  # column by column, since fig.legend fills each column before the next
LANE_H, VERSION_GAP, PAD = 0.115, 0.075, 0.02  # inches: one lane, the gap between the versions, the room of the outline
MARK_KIND = "diagnosis"  # the longest span of this kind on the Baseline is outlined
RANK_TOOL = "rank_root_causes"
JITTER_SHARE = 0.6  # share of one cycle over which the calls of the episodes at that cycle spread, in case order
MAX_TICKS = 12  # one tick per cycle up to this many cycles, round steps beyond
RANK_AXES_H = 1.35  # inches
MARKERS, MARKER_PT = ("o", "^"), 3.2  # a second shape for the Optimized calls, since the two colors are close in gray


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times"], "font.size": FONT_PT,
        "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
        "axes.linewidth": LINE_W, "xtick.major.width": LINE_W, "ytick.major.width": LINE_W,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42, "svg.fonttype": "none", "hatch.linewidth": 0.6,
        "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    })


def nice_step(top, ticks=3):
    """The smallest step of 1, 2 or 5 times a power of ten that covers the top in at most ticks + 1 steps."""
    p = 10 ** math.floor(math.log10(top / (ticks + 1)))
    return next(m * p for m in (1, 2, 5, 10) if top / (m * p) <= ticks + 1)


def text_w_in(fig, text):
    """Width in inches of a text at FONT_PT in the figure's font."""
    t = fig.text(0, 0, text)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def save(fig, out):
    """Saves the figure at exactly the column width, cut to the height of its content with EDGE_PAD of white above and below."""
    W = COLUMN_PT / TEX_PT_PER_IN
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    if tight.x0 < -1e-6 or tight.x1 > W + 1e-6:
        raise ValueError(f"{out.name}: content spans {tight.x0:.3f} to {tight.x1:.3f} in, wider than the column ({W} in)")
    fig.savefig(out, bbox_inches=Bbox([[0, tight.y0 - EDGE_PAD], [W, tight.y1 + EDGE_PAD]]), metadata={"CreationDate": None, "Creator": None})
    plt.close(fig)


def load(root, entry):
    path = root / entry["file"]
    if hashlib.md5(path.read_bytes()).hexdigest() != entry["md5"]:
        raise ValueError(f"{entry['file']}: its md5 is not {entry['md5']}, the file that the figures were drawn from")
    return json.loads(path.read_text(encoding="utf-8"))


def timeline_case(values, episodes):
    """The case of the timeline: among the cases on which both versions make the same tool calls, the one at the lower median of the
    Baseline CausalDiagnosis MCP seconds over the Optimized ones. It must be the case and the count that the report prints."""
    base, opt = (episodes["lines"][v] for v in VERSIONS)
    same = sorted((base[s]["sums"]["diagnosis"] / opt[s]["sums"]["diagnosis"], int(s)) for s in base if base[s]["calls"] == opt[s]["calls"])
    case = str(same[(len(same) - 1) // 2][1])
    if int(values.number("CASE_T_SEED")) != int(case) or int(values.number("HEAD_EP_SAME_CALLS")) != len(same):
        raise ValueError(f"the data gives case {case} of {len(same)} with the same calls, values.json case "
                         f"{values.number('CASE_T_SEED')} of {values.number('HEAD_EP_SAME_CALLS')}")
    return case


def waits(episode):
    """The episode without its model requests, as (start, end, cause): its own spans, and "other" wherever none runs."""
    spans = sorted((s["a"], s["b"], s["kind"]) for s in episode["spans"] if s["kind"] in TIMELINE_COLOR and s["kind"] != "other")
    out, at = [], 0.0
    for a, b, kind in spans + [(episode["T"], episode["T"], None)]:
        assert a >= at - 1e-6, (a, at)  # one thing at a time, since the lanes would hide an overlap
        if a > at:
            out.append((at, a, "other"))
        if kind not in (None, "model"):
            out.append((a, b, kind))
        at = max(at, b)
    return out


def draw_timeline(values, episodes, out):
    setup()
    case = timeline_case(values, episodes)
    runs = [episodes["lines"][v][case] for v in VERSIONS]
    t_max = max(e["T"] for e in runs)
    W = COLUMN_PT / TEX_PT_PER_IN
    fig = plt.figure(figsize=(W, 3))
    gap = 0.06  # inches between two words of a row head, and between the head and its lane
    lane_w = max(text_w_in(fig, t) for t in LANES)
    left = EDGE_PAD + max(text_w_in(fig, t) for t in VERSIONS) + gap + lane_w + gap
    right = 0.02
    per_s = (W - left - right) / t_max  # inches per second
    axes_h = PAD + 4 * LANE_H + VERSION_GAP + PAD
    ax = fig.add_axes([left / W, 1 - (0.02 + axes_h) / 3, (W - left - right) / W, axes_h / 3])
    ax.set_xlim(0, t_max)
    ax.set_ylim(0, axes_h)
    marked = None
    for k, (episode, name) in enumerate(zip(runs, VERSIONS)):
        low = PAD + (1 - k) * (2 * LANE_H + VERSION_GAP)  # bottom of the lane "GPU waits"
        busy = [(s["a"], s["b"], "model") for s in episode["spans"] if s["kind"] == "model"]
        for lane, y, blocks in ((LANES[0], low + LANE_H, busy), (LANES[1], low, waits(episode))):
            for a, b, kind in blocks:
                ax.add_patch(Rectangle((a, y), b - a, LANE_H, facecolor=TIMELINE_COLOR[kind], edgecolor="white", lw=SEPARATOR_W))
            ax.text(-gap / per_s, y + LANE_H / 2, lane, ha="right", va="center")
        ax.text(-(gap + lane_w + gap) / per_s, low + LANE_H, name, ha="right", va="center")
        if k == 0:
            marked = max((b for b in waits(episode) if b[2] == MARK_KIND), key=lambda b: b[1] - b[0])
            ax.add_patch(Rectangle((marked[0], low - PAD), marked[1] - marked[0], LANE_H + 2 * PAD, facecolor="none", edgecolor=TEXT, lw=LINE_W))
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_yticks([])
    ticks = list(range(0, int(t_max) + 1, int(nice_step(t_max, ticks=4))))
    ax.set_xticks(ticks)
    ax.set_xlabel("seconds since the start of the episode", labelpad=1.5)
    fig.canvas.draw()
    _, y_fig = fig.transFigure.inverted().transform((0, ax.xaxis.label.get_window_extent(fig.canvas.get_renderer()).y0))
    fig.legend(handles=[Patch(facecolor=TIMELINE_COLOR[kind], edgecolor="none", lw=0) for kind, _ in LEGEND], labels=[t for _, t in LEGEND],
               ncol=2, loc="upper center", bbox_to_anchor=(0.5, y_fig), frameon=False, borderaxespad=0.2, borderpad=0, handlelength=1.0,
               handleheight=0.9, handletextpad=0.4, columnspacing=0.8, labelspacing=0.3)
    save(fig, out)
    return case


def rank_points(episodes, cycles):
    """Every call of the ranking tool as (cycle, case index, seconds), per version."""
    series = []
    for version in VERSIONS:
        points = []
        for i, case in enumerate(sorted(episodes["lines"][version], key=int)):
            diagnosis = [s for s in episodes["lines"][version][case]["spans"] if s["kind"] == "diagnosis"]
            calls = cycles["lines"][version][case]
            assert [s["tool"] for s in diagnosis] == calls["tools"], f"the cycles do not match the spans of {version} {case}"
            points += [(c, i, s["b"] - s["a"]) for s, c in zip(diagnosis, calls["cycles"]) if s["tool"] == RANK_TOOL and c is not None]
        series.append(points)
    return series


def draw_rank_calls(episodes, cycles, out):
    setup()
    series = rank_points(episodes, cycles)
    n_cases = max(p[1] for points in series for p in points) + 1
    cmax = max(p[0] for points in series for p in points)
    vmax = max(p[2] for points in series for p in points)
    step = nice_step(vmax)
    ymax = step * math.ceil(vmax / step)
    W = COLUMN_PT / TEX_PT_PER_IN
    fig = plt.figure(figsize=(W, 3))
    ylabel_w = text_w_in(fig, str(int(ymax))) + 0.04 + FONT_PT * 1.2 / 72 + 0.06
    ax = fig.add_axes([ylabel_w / W, 1 - (0.05 + RANK_AXES_H) / 3, (W - ylabel_w - 0.04) / W, RANK_AXES_H / 3])
    X = lambda c, i: c + (i - (n_cases - 1) / 2) * JITTER_SHARE / n_cases  # noqa: E731
    for points, label, marker, color in zip(series, VERSIONS, MARKERS, (BASELINE, GPU_WORK)):
        ax.plot([X(c, i) for c, i, _ in points], [v for _, _, v in points], ls="none", marker=marker, ms=MARKER_PT, mew=0, color=color, label=label)
    ax.set_xlim(-0.5, cmax + 0.5)
    ax.set_ylim(0, ymax)
    ax.set_yticks(range(0, int(ymax) + 1, int(step)))
    cstep = 1 if cmax + 1 <= MAX_TICKS else nice_step(cmax, ticks=MAX_TICKS // 2)
    ax.set_xticks(range(0, cmax + 1, int(cstep)))
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("cycle of the call", labelpad=1.5)
    ax.set_ylabel("seconds per ranking call", labelpad=2)
    ax.legend(loc="upper left", frameon=False, borderaxespad=0.2, handletextpad=0.2, labelspacing=0.3, markerscale=1.2)
    save(fig, out)


def draw(values, root, figs):
    """Draws both figures into figs from the data files that values.json names."""
    episodes, cycles = (load(root, values.doc["figures"][key]) for key in ("episodes", "cycles"))
    figs.mkdir(exist_ok=True)
    draw_timeline(values, episodes, figs / "report_fig_timeline.pdf")
    draw_rank_calls(episodes, cycles, figs / "report_fig_rank_calls.pdf")
    return 2
