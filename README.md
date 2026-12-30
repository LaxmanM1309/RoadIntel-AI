# RoadIntel AI

[![tests](https://github.com/LaxmanM1309/RoadIntel-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/LaxmanM1309/RoadIntel-AI/actions/workflows/tests.yml)

An open-source road damage inspection and benchmarking extension built on [Vivek Vagale's road-hazard](https://github.com/VivekVagale/road-hazard). It uses the upstream YOLO11n model to detect potholes and three categories of road cracks. This fork adds AI-assisted inspection analytics, correctness testing, performance evaluation and a reproducible local serving workflow.

## Extension features

- Three levels of **visual image coverage** (low, moderate and high) calculated from clipped bounding boxes. These are heuristic categories affected by perspective and camera distance.
- Rolling metrics over up to 100 recent browser detections, including median and p95 pipeline latency and estimated processing throughput.
- Per-frame CSV report containing damage type, confidence, image coverage and visual severity.
- A Python NMS challenge evaluator with a deliberately incorrect baseline, shared correctness fixtures and regression tests against the JavaScript NMS actually used by the browser.
- ONNX CPU benchmark with repeated trials, stage-level latency, two confidence thresholds and a JSON report.
- Docker static web serving and GitHub Actions for Python and JavaScript tests.

## Verification and measured results

| Check | Result |
|---|---:|
| Automated tests in audit | 44/44 (15 Python + 29 JavaScript) |
| Shared NMS correctness cases | 13/13 in each language |
| Deliberately class-blind baseline | 11/13 |
| Controlled CPU inference benchmark | 12 images × 3 repeats = 36 measured runs |
| Repeatable prediction counts | 12/12 images |
| Median CPU pipeline latency (audit) | 151.000 ms |
| P95 CPU pipeline latency (audit) | 264.408 ms |
| Median CPU inference latency (audit) | 130.631 ms |
| Median CPU postprocessing latency (audit) | 0.433 ms |
| Estimated CPU pipeline throughput (audit) | 6.344 images/s |

The updated version also passed a Chromium smoke test with the real ONNX model, sample switching, CSV export, confidence adjustment and timing reset. Audit measurements used ONNX Runtime 1.32.0 on an AMD EPYC 9V74 Linux environment with one intra-op thread and three warm-up runs. See the [measured JSON report](benchmarks/results/audit_cpu.json) for exact settings and all per-image prediction counts. Browser/WASM and Python/CPU timings are distinct.

An earlier Windows run of the benchmark with 12 fixtures measured 1.8722 ms median and 1.9902 ms p95 on 225 synthetic boxes over 30 trials. The benchmark now contains an additional regression fixture and a numerical robustness fix, so repeat it to measure the current version.

## Quick start

Prerequisites: Python 3.11+, a current browser, and Node.js for JavaScript tests. Keep the pretrained model in the ignored local directory `web/models/`. The model used here is from the upstream deployment; its embedded licence is AGPL-3.0. The MIT source licence is preserved. Review model terms before redistribution or other deployment; the command below obtains a local copy directly from its original host.

PowerShell:

```powershell
New-Item -ItemType Directory -Force web/models
curl.exe -fL "https://vivekvagale.github.io/road-hazard/models/yolo11n.onnx" -o "web/models/yolo11n.onnx"
Get-FileHash web/models/yolo11n.onnx -Algorithm SHA256
python -m http.server 8000 --bind 127.0.0.1 --directory web
```

Model SHA-256 used in the audit: `a93a8e1735aaf6cd502d13be54684b6335eb8cca1eec270d053e43550531e1f9`. If the upstream model changes, verify its metadata and compatibility before using it. Open http://localhost:8000. Internet access is needed for the browser's ONNX Runtime Web CDN assets on first load. New inspection features appear below the detector.

### Docker

With the model already at `web/models/yolo11n.onnx`:

```sh
docker build -t roadintel-ai .
docker run --rm --name roadintel-container -p 127.0.0.1:8000:8000 roadintel-ai
```

The container serves static assets. ONNX inference executes on the client in the browser. The Docker image is intended for local development; do not publish a model-containing image without checking the model's distribution terms.

### Test and benchmark

```sh
python -m pip install pytest
python -m pytest tests -q
node --test tests/inspection.test.cjs
python benchmarks/benchmark.py
python benchmarks/benchmark.py --candidate baseline
```

The baseline exits with status 1 by design. Optional repeatable real-image inference benchmark:

```sh
python -m pip install numpy pillow onnxruntime
python benchmarks/inference_benchmark.py --output benchmarks/results/local_cpu.json
```

## Architecture and limitations

```mermaid
flowchart TD
    A[Image or video] --> B[Letterbox preprocessing]
    B --> C[YOLO11 ONNX]
    C --> D[Decode and class-aware NMS]
    D --> E[Inspection report and CSV]
    D --> F[Rolling pipeline metrics]
    G[Shared NMS fixtures] --> D
    G --> H[Python benchmark]
```

Decreasing confidence from 0.25 to 0.10 yielded 30 vs 56 retained predictions across 12 sample images in the controlled CPU evaluation. These counts do not measure precision or recall. Difficult imagery such as water-filled potholes and rural road surfaces can yield false negatives or oversized boxes. This tool is a prototype for inspection assistance, with no guarantee of road safety or physical pothole severity.

See [verification details and interview notes](docs/ROADINTEL.md). The original training pipeline, geotagging, model, results and sample imagery are from the upstream project; the original author's reported mAP and training gains are not results of this extension. See the [upstream README](https://github.com/VivekVagale/road-hazard#readme) for dataset preparation, training and original evaluation, and the [upstream demo](https://vivekvagale.github.io/road-hazard/) for the original interface.

## Attribution

- Original code by Vivek Vagale, under the retained [MIT licence](LICENSE).
- Ultralytics YOLO11 model, with AGPL-3.0 licence identified in ONNX metadata. See [Ultralytics licensing](https://www.ultralytics.com/license).
- RDD2022 sample images by Arya, Maeda, Ghosh, Toshniwal and Sekimoto ([dataset](https://doi.org/10.6084/m9.figshare.21431547), CC BY 4.0). Samples retained from the upstream source. No full dataset is included.
- RoadIntel extension integrated and validated by Laxman M with AI-assisted implementation.
