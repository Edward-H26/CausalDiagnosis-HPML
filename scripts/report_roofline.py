"""The roofline values of the course report: how fast the A100 decodes against the peaks of its data sheet.

report_numbers.py calls compute(). The serving engine writes one log line per batch, and results/report/serving_batches.csv holds these
lines of the Baseline run on the test cases in their order, without their clock times. A decode line reports DECODE_STEPS decode steps
and the context length at its end. The bytes and the floating point operations (FLOPs) of a step are counted from the configuration of
granite-3.3-8b-instruct, so the memory traffic is a count times the logged speed, not a reading of a hardware counter."""
import csv
import functools
import statistics

EPISODES = "profile_test_baseline.csv"  # the stage profile of the same run, beside the batches
# NVIDIA A100 Tensor Core GPU data sheet (June 2021), column A100 80GB SXM: GB/s of GPU memory, and TFLOP/s of the BFLOAT16 Tensor Cores without sparsity
PEAK_GB_S = 2039
PEAK_BF16_TFLOP_S = 312
# config.json of ibm-granite/granite-3.3-8b-instruct: hidden size, feed-forward size, layers, heads, key and value heads, vocabulary
HIDDEN, FFN, LAYERS, HEADS, KV_HEADS, VOCAB = 4096, 12800, 40, 32, 8, 49159
BF16_BYTES = 2
DECODE_STEPS = 40  # decode steps that the engine reports in one line
MIN_PREFILL_TOKENS = 64  # a shorter prefill is the tail of a cached prompt

HEAD = HIDDEN // HEADS
KV = KV_HEADS * HEAD
LAYER_PARAMS = HIDDEN * (2 * HIDDEN + 2 * KV) + 3 * HIDDEN * FFN
EMBEDDING = VOCAB * HIDDEN
WEIGHT_BYTES = BF16_BYTES * (LAYERS * LAYER_PARAMS + EMBEDDING)  # the output layer reads the embedding matrix
KV_BYTES = LAYERS * 2 * KV * BF16_BYTES  # keys and values per token of context
ATTENTION_FLOP = LAYERS * 4 * HEADS * HEAD  # two matrix products per token of context
# activations that a prefill reads and writes per token when no operation is fused
ACTIVATION_BYTES = LAYERS * BF16_BYTES * (HIDDEN + 2 * (HIDDEN + 2 * KV) + 4 * HIDDEN + 4 * FFN + 2 * FFN + HIDDEN)


def step_flop(context):
    return 2 * (LAYERS * LAYER_PARAMS + EMBEDDING) + ATTENTION_FLOP * context


def step_bytes(context):
    return WEIGHT_BYTES + KV_BYTES * context


def quantile(xs, p):
    return sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]


def line_fit(xs, ys):
    """Intercept, slope, and coefficient of determination of the least-squares line."""
    mx, my = statistics.mean(xs), statistics.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    intercept = my - slope * mx
    residual = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    return intercept, slope, 1 - residual / sum((y - my) ** 2 for y in ys)


@functools.cache
def compute(batches):
    """The values by name, and the decode windows as rows of context, tokens per second, FLOP per byte, and TFLOP per second."""
    decode, prefill, after_prefill = [], [], False
    with open(batches, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["batch"] == "decode":
                decode.append((int(r["tokens"]), float(r["tokens_per_s"]), after_prefill))
            else:
                prefill.append((int(r["tokens"]), int(r["cached_tokens"])))
            after_prefill = r["batch"] == "prefill"
    with open(batches.with_name(EPISODES), encoding="utf-8", newline="") as f:
        model_seconds = [float(r["model_s"]) for r in csv.DictReader(f) if not r["left_out"] and r["total_s"]]
    # the first line after a prefill spans the wait before its request, so it is no speed; a line logged as its request ends shows context
    # 0, so it counts for the decode time and not for the intensity
    speeds = [d for d in decode if not d[2] and d[1] > 1]
    windows = [d for d in speeds if d[0] > 0]
    spanning = [d for d in decode if d[2] or d[1] <= 1]
    context, tokens_per_s = [d[0] for d in windows], [d[1] for d in windows]
    intensity = [step_flop(c) / step_bytes(c) for c in context]
    tb_s = [t * step_bytes(c) / 1e12 for t, c in zip(tokens_per_s, context)]
    tflop_s = [t * step_flop(c) / 1e12 for t, c in zip(tokens_per_s, context)]
    intercept, slope, r2 = line_fit(context, [1 / t for t in tokens_per_s])
    decode_s = sum(DECODE_STEPS / d[1] for d in speeds) + sum(DECODE_STEPS * (intercept + slope * d[0]) for d in spanning)
    prefill_low = []
    for n, cached in prefill:
        if n >= MIN_PREFILL_TOKENS:
            flop = 2 * LAYERS * LAYER_PARAMS * n + 2 * EMBEDDING + ATTENTION_FLOP * (n * cached + n * (n + 1) / 2)
            prefill_low.append(flop / (step_bytes(cached + n) + ACTIVATION_BYTES * n))
    values = {"ROOF_PEAK_BW": PEAK_GB_S, "ROOF_PEAK_BF16": PEAK_BF16_TFLOP_S, "ROOF_RIDGE": PEAK_BF16_TFLOP_S * 1e12 / (PEAK_GB_S * 1e9),
              "ROOF_DEC_WINDOWS": len(windows), "ROOF_DEC_TPS_MED": statistics.median(tokens_per_s),
              "ROOF_DEC_CTX_LO": quantile(context, .1), "ROOF_DEC_CTX_HI": quantile(context, .9),
              "ROOF_WEIGHT_GB": WEIGHT_BYTES / 1e9, "ROOF_KV_KB": KV_BYTES / 1e3,
              "ROOF_DEC_AI_MIN": min(intensity), "ROOF_DEC_AI_MAX": max(intensity), "ROOF_DEC_AI_MED": statistics.median(intensity),
              "ROOF_DEC_TBS_MED": statistics.median(tb_s), "ROOF_DEC_BW_PCT": 100 * statistics.median(tb_s) * 1e3 / PEAK_GB_S,
              "ROOF_DEC_TFLOPS_MED": statistics.median(tflop_s), "ROOF_DEC_FLOP_PCT": 100 * statistics.median(tflop_s) / PEAK_BF16_TFLOP_S,
              "ROOF_DEC_MS0": 1e3 * intercept, "ROOF_DEC_MS_PER_K": 1e6 * slope, "ROOF_DEC_FIT_R2": r2,
              "ROOF_DEC_SHARE": 100 * decode_s / len(model_seconds) / statistics.mean(model_seconds),
              "ROOF_PRE_AI_LO": quantile(prefill_low, .1)}
    return {"values": {name: {"value": value} for name, value in values.items()}, "rows": list(zip(context, tokens_per_s, intensity, tflop_s))}
