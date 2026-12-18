"""Write the numbers and the figure data of the course report from report/values.json and the files that it names.

    python scripts/report_numbers.py

report/values.json holds the values behind report/numbers.tex, and the LaTeX source states a few further numbers itself. A value has one
of three forms: computed here from a file of the repository, in most cases a source record of results/report/ (its file, the file's md5,
how it is read, and the expression that names the value in it), a formula over other values, or a value that is kept as recorded, with
the source that it names. The script computes every value of the first two forms, checks each value of the first form against the value
of the report, and writes report/numbers.tex, one macro per value as the report prints it, the tables of report/data/ that the figures
of the report read, and two figure PDFs of report/figs/ (scripts/report_figures.py). It prints how many values it computed and how
many it kept as recorded."""
import ast
import csv
import hashlib
import json
import math
import operator
import re
import statistics
from pathlib import Path

import report_figures
import report_roofline

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "report"
VALUES = REPORT / "values.json"

# how a value of each unit is printed; seconds below SMALL_SECONDS keep one decimal, since a whole number would hide them
FORMATS = {"s": "{:.0f}", "s0": "{:.0f}", "x": "{:.1f}", "pct": "{:.0f}", "GB": "{:.0f}", "MB": "{:.0f}", "count": "{:.0f}", "min": "{:.0f}",
           "ratio": "{:.1f}", "k": "{:.1f}", "s1": "{:.1f}", "s2": "{:.2f}", "x3": "{:.3f}", "x2": "{:.2f}", "pct1": "{:.1f}", "usd2": "{:.2f}",
           "GBps": "{:.0f}", "TBps2": "{:.2f}", "TFLOPS": "{:.0f}", "TFLOPS1": "{:.1f}", "FLOPpB": "{:.0f}", "FLOPpB1": "{:.1f}",
           "perh1": "{:.1f}", "tps1": "{:.1f}", "tps2": "{:.2f}", "GB1": "{:.1f}", "kB2": "{:.2f}", "FLOPpB2": "{:.2f}", "W": "{:.0f}", "B2": "{:.2f}",
           "ms1": "{:.1f}", "ms3": "{:.3f}", "r3": "{:.3f}", "p2": "{:.2f}"}
SMALL_SECONDS = 10
DIGITS = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen",
          "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen", "Twenty")
URL_MACROS = {"githubURL": "github", "dashboardURL": "dashboard", "explorerURL": "explorer"}
URL_SAFE = re.compile(r"https://[A-Za-z0-9./_~:=-]+")  # no character that TeX reads as a comment, a parameter or a group inside a macro body
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def form(unit, value):
    """A value as the report prints it in the form of its unit; a value that rounds to zero is printed without a minus sign."""
    if unit == "text":
        return value
    text = ("{:.1f}" if unit == "s" and abs(value) < SMALL_SECONDS else FORMATS[unit]).format(value)
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def macro(name):
    """The LaTeX macro of a value: val and the name in capitalized parts, a number spelled out (SRV12_B gives valSrvTwelveB), digit by
    digit beyond DIGITS."""
    parts = re.findall(r"[A-Z]+|\d+", name)
    return "val" + "".join(p.capitalize() if not p.isdigit() else DIGITS[int(p)] if int(p) < len(DIGITS) else "".join(DIGITS[int(d)] for d in p)
                           for p in parts)


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def pair_means(data, side):
    """The mean of the two runs of each scripted episode, in the order of the source file."""
    return [mean(runs) for runs in zip(*data["pairs"][side])]


def pair_ratio(data, k):
    """The speedup of the k-th scripted episode, 0 being the one with the longest baseline."""
    before, after = pair_means(data, "baseline"), pair_means(data, "optimized")
    i = sorted(range(len(before)), key=lambda j: -before[j])[k]
    return before[i] / after[i]


def row(rows, **match):
    hits = [r for r in rows if all(r[k] == v for k, v in match.items())]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} rows match {match}")
    return hits[0]


def starts(rows, column, prefix):
    """The one row whose cell in column starts with prefix, as the label of a row of a Markdown table does."""
    hits = [r for r in rows if r[column].startswith(prefix)]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} rows of column {column!r} start with {prefix!r}")
    return hits[0]


def md_rows(path):
    """The rows of the first Markdown table of a file as dicts keyed by its header cells."""
    lines = path.read_text(encoding="utf-8").split("\n")
    cells = lambda line: [c.strip() for c in line.strip()[1:-1].split("|")]  # noqa: E731
    for i in range(len(lines) - 1):
        if lines[i].startswith("|") and re.fullmatch(r"\|(\s*:?-+:?\s*\|)+", lines[i + 1].strip()):
            header, rows = cells(lines[i]), []
            for line in lines[i + 2:]:
                if not line.startswith("|"):
                    break
                rows.append(dict(zip(header, cells(line))))
            return rows
    raise ValueError(f"{path}: no Markdown table")


HELPERS = {"mean": mean, "pair_means": pair_means, "pair_ratio": pair_ratio, "row": row, "starts": starts, "re": re, "len": len, "min": min,
           "max": max, "sum": sum, "sorted": sorted, "float": float, "int": int, "zip": zip}


def source_file(source):
    """The source record of a value, refused when it is not the file that the value was read from."""
    path = ROOT / source["file"]
    if hashlib.md5(path.read_bytes()).hexdigest() != source["md5"]:
        raise ValueError(f"{source['file']}: its md5 is not {source['md5']}, the file that the report read")
    return path


def read(source):
    """The value that the expression of a source names in its file."""
    path = source_file(source)
    env = dict(HELPERS, __builtins__={})
    if source["read"] == "json":
        env["J"] = json.loads(path.read_text(encoding="utf-8"))
    elif source["read"] == "csv":
        with open(path, encoding="utf-8", newline="") as f:
            env["ROWS"] = list(csv.DictReader(f))
    elif source["read"] == "line":
        env["LINE"] = path.read_text(encoding="utf-8").split("\n")[source["line"] - 1]
    elif source["read"] == "md":
        env["ROWS"] = md_rows(path)
    elif source["read"] == "text":
        env["TEXT"] = path.read_text(encoding="utf-8")
    elif source["read"] == "roofline":
        env["J"] = report_roofline.compute(path)
    else:
        raise ValueError(f"{source['file']}: unknown way of reading {source['read']}")
    return eval(source["expr"], env)


class Values:
    """The values of values.json: computed from their source records, derived by their formulas, or recorded."""

    def __init__(self, doc):
        self.doc, self.entries, self.computed = doc, doc["values"], {}
        for name, entry in self.entries.items():
            if "source" in entry:
                value = read(entry["source"])
                if form(entry["unit"], value) != form(entry["unit"], entry["value"]) or (
                        entry["unit"] != "text" and not math.isclose(value, entry["value"], rel_tol=1e-9, abs_tol=1e-12)):
                    raise ValueError(f"{name}: {entry['source']['file']} gives {value}, the report printed {entry['value']}")
                self.computed[name] = value

    def number(self, name):
        entry = self.entries[name]
        if "formula" in entry:
            return self._evaluate(ast.parse(entry["formula"], mode="eval").body)
        return self.computed.get(name, entry.get("value"))

    def _evaluate(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self.number(node.id)
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](self._evaluate(node.left), self._evaluate(node.right))
        raise ValueError(f"formula part not allowed: {ast.dump(node)}")

    def text(self, name):
        return form(self.entries[name]["unit"], self.number(name))


def episode_range(values):
    """The smallest and the largest speedup of a scripted episode, and the percent by which the server time of each falls."""
    names = [name for name in values.entries if re.fullmatch(r"EPX_\d+", name)]
    if not names:
        return []
    ends = (("valEpxMin", min, "smallest"), ("valEpxMax", max, "largest"))
    lines = ["\\newcommand{\\%s}{%s}%% %s speedup of a scripted episode, over %s to %s [x]"
             % (name, values.text(pick(names, key=values.number)), word, names[0], names[-1]) for name, pick, word in ends]
    return lines + ["\\newcommand{\\%sCut}{%s}%% percent by which the server time of the scripted episode with the %s speedup falls [pct]"
                    % (name, form("pct", 100 - 100 / values.number(pick(names, key=values.number))), word) for name, pick, word in ends]


def url_macros(doc):
    """One macro per public address of the report, each a link."""
    for key in URL_MACROS.values():
        if not URL_SAFE.fullmatch(doc[key]):
            raise ValueError(f"{key}: {doc[key]!r} holds a character that a macro body cannot carry")
    return ["\\newcommand{\\%s}{\\url{%s}}%% the address %s" % (name, doc[key], key) for name, key in URL_MACROS.items()]


def write_numbers(values):
    lines = ["% Written by scripts/report_numbers.py from report/values.json. Do not edit: change values.json or a source record and run it again."]
    for name, entry in values.entries.items():
        lines.append("\\newcommand{\\%s}{%s}%% %s [%s]" % (macro(name), values.text(name), name, entry["unit"]))
    lines += episode_range(values) + url_macros(values.doc)
    (REPORT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def segments(pairs, y):
    """Line segments at height y, parted by a row that a plot reads as a jump."""
    return [row for a, b in pairs for row in ((a, y), (b, y), (None, None))]


def mean_sd(seconds):
    """The height of a bar and its error bar: the mean and the sample standard deviation."""
    return statistics.fmean(seconds), statistics.stdev(seconds)


def write_figure_data(values):
    """The tables of report/data/ that the figures of the report read, from the figure data that the value FIGURE_DATA names."""
    data = json.loads(source_file(values.entries[values.doc["figure_data"]]["source"]).read_text(encoding="utf-8"))
    before, after = pair_means(data, "baseline"), pair_means(data, "optimized")
    order = sorted(range(len(before)), key=lambda i: -before[i])
    tables = {"timeline_server.dat": ("t lane", segments(data["timeline"]["diag"], 1)),
              "timeline_model.dat": ("t lane", segments(data["timeline"]["model"], 0)),
              "layers_bars.dat": ("layer mean sd", [(k, *mean_sd(layer)) for k, layer in enumerate(data["layers"].values())]),
              "calls_bars.dat": ("call mean sd", [(k, *mean_sd([c[end] for c in data["calls"]])) for k, end in enumerate((0, -1))]),
              "pairs_bars.dat": ("baseline baseline_sd optimized optimized_sd", [(*mean_sd(before), *mean_sd(after))]),
              "pairs.dat": ("rank baseline optimized speedup cut",
                            [(k + 1, before[i], after[i], values.text("EPX_%d" % (k + 1)), form("pct", 100 - 100 / values.number("EPX_%d" % (k + 1))))
                             for k, i in enumerate(order)])}
    (REPORT / "data").mkdir(exist_ok=True)
    for name, (header, rows) in tables.items():
        body = [" ".join("nan" if x is None else (x if isinstance(x, str) else "%.4f" % x) for x in r) for r in rows]
        (REPORT / "data" / name).write_text("\n".join([header, *body]) + "\n", encoding="utf-8")
    return len(tables)


if __name__ == "__main__":
    values = Values(json.loads(VALUES.read_text(encoding="utf-8")))
    recorded = [name for name, entry in values.entries.items() if "source" not in entry and "formula" not in entry]
    formulas = sum("formula" in entry for entry in values.entries.values())
    write_numbers(values)
    tables = write_figure_data(values)
    figures = report_figures.draw(values, ROOT, REPORT / "figs")
    print(f"report/numbers.tex: {len(values.entries)} values, {len(values.computed)} computed from their source files, {formulas} by formula, "
          f"{len(recorded)} kept as recorded; report/data: {tables} tables; report/figs: {figures} figures")
    by_source = {}
    for name in recorded:
        by_source.setdefault(values.entries[name]["recorded"], []).append(name)
    for key, names in by_source.items():
        print(f"  recorded, {values.doc['recorded_sources'][key]}: {len(names)} values")
