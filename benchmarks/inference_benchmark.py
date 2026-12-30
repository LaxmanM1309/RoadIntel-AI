"""Repeatable CPU inference benchmark on the upstream sample images.

Measures preprocessing, ONNX inference and Python postprocessing separately.
No accuracy claims: sample images do not include annotation files.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import onnxruntime as ort
from benchmark import nms

ROOT = Path(__file__).resolve().parents[1]


def preprocess(path):
    with Image.open(path) as photo:
        image = ImageOps.exif_transpose(photo).convert("RGB")
        w, h = image.size
        scale = min(640 / w, 640 / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        px, py = (640 - nw) // 2, (640 - nh) // 2
        frame = Image.new("RGB", (640, 640), (114, 114, 114))
        frame.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (px, py))
        tensor = np.asarray(frame, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    return np.ascontiguousarray(tensor), (w, h, scale, px, py)


def decode(output, geometry, confidence):
    if output.shape != (1, 8, 8400):
        raise ValueError(f"Unexpected model output: {output.shape}")
    w, h, scale, px, py = geometry
    rows = []
    candidates = output[0].T
    scores = candidates[:, 4:]
    labels = scores.argmax(axis=1)
    best = scores.max(axis=1)
    for idx in np.flatnonzero(best >= confidence):
        x, y, bw, bh = map(float, candidates[idx, :4])
        if not all(map(math.isfinite, (x, y, bw, bh, best[idx]))):
            continue
        rows.append((max(0, (x-bw/2-px)/scale), max(0,(y-bh/2-py)/scale),
                     min(w, (x+bw/2-px)/scale), min(h,(y+bh/2-py)/scale),
                     float(best[idx]), int(labels[idx])))
    return len(rows), len(nms(rows, .45))


def summarize(samples):
    values = sorted(samples)
    return dict(median_ms=round(statistics.median(values), 3),
                p95_ms=round(values[math.ceil(.95*len(values))-1], 3))


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or platform.machine()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT/"web/models/yolo11n.onnx")
    p.add_argument("--samples", type=Path, default=ROOT/"web/samples")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.repeats < 1 or args.threads < 1:
        p.error("repeats and threads must be positive")
    images = sorted(args.samples.glob("*.jpg"))
    if not images:
        p.error("No JPG files in sample folder")
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    def run(path):
        t0 = time.perf_counter_ns()
        tensor, geometry = preprocess(path)
        t1 = time.perf_counter_ns()
        out = session.run(None, {input_name: tensor})[0]
        t2 = time.perf_counter_ns()
        counts = decode(out, geometry, .25)
        t3 = time.perf_counter_ns()
        # The alternative confidence is evaluated on the same inference output
        # outside the timed path. Report prediction counts only.
        low_counts = decode(out, geometry, .10)
        times = [(b-a)/1e6 for a,b in ((t0,t1),(t1,t2),(t2,t3),(t0,t3))]
        return times, counts, low_counts

    for _ in range(3):
        run(images[0])
    stages = {key: [] for key in ("preprocessing", "inference", "postprocessing", "pipeline")}
    first_counts, repeat_counts = {}, {}
    for _ in range(args.repeats):
        for path in images:
            times, normal, low = run(path)
            for key, value in zip(stages, times):
                stages[key].append(value)
            prediction_counts = {"0.25": {"candidates": normal[0], "retained": normal[1]},
                                 "0.10": {"candidates": low[0], "retained": low[1]}}
            first_counts.setdefault(path.name, prediction_counts)
            repeat_counts.setdefault(path.name, True)
            repeat_counts[path.name] &= first_counts[path.name] == prediction_counts
    report = {
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "processor": cpu_model(), "onnxruntime": ort.__version__,
                        "provider": "CPUExecutionProvider", "intra_op_threads": args.threads},
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "sample_images": len(images), "warmup_runs": 3, "repeats_per_image": args.repeats,
        "measured_runs": len(stages["pipeline"]), "confidence": .25, "nms_iou": .45,
        "timing": {key: summarize(values) for key, values in stages.items()},
        "estimated_pipeline_throughput_per_s": round(1000*len(stages["pipeline"])/sum(stages["pipeline"]), 3),
        "consistent_prediction_counts": sum(repeat_counts.values()),
        "prediction_counts_by_threshold": {
            threshold: {"candidates": sum(v[threshold]["candidates"] for v in first_counts.values()),
                        "retained": sum(v[threshold]["retained"] for v in first_counts.values())}
            for threshold in ("0.25","0.10")
        },
        "per_image": first_counts,
        "note": "Timing excludes model initialization, alternate threshold, browser rendering and camera capture. Counts do not establish correctness or model accuracy."
    }
    result = json.dumps(report, indent=2)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
