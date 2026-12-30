# RoadBench | Duplicate detection challenge

Companion to https://github.com/VivekVagale/road-hazard by Vivek Vagale.
This directory contains a separate Python evaluation exercise. It includes no weights, upstream code or data. The shared fixtures also exercise the JavaScript NMS function used by the browser.

## Candidate task
Implement nms(rows, threshold) in candidate.py using Python 3.11. Each tuple contains x1,y1,x2,y2,confidence,class_id. Discard nonfinite and nonpositive-area boxes. Return original indices in descending confidence order, breaking ties by earlier input. Suppress only if a previously retained box of the same class has continuous-coordinate intersection over union strictly greater than threshold. A suppressed box cannot suppress another. Example: identical boxes for a crack and pothole must both survive.

## Run from this folder
    python benchmark.py
    python benchmark.py --candidate baseline
    python benchmark.py --candidate candidate

Reference should pass all 13 public cases. The intentionally class-blind baseline should pass 11, fail two and exit 1. Score is exact cases passed. Only run trusted modules, as the runner executes Python directly. These public cases are regression checks, not a hidden evaluation. Add new cases independently before grading an agent.

## Optional real-image check
    python -m pip install numpy pillow onnxruntime
    python model_check.py path/to/model.onnx path/to/photo.jpg

Requires float32 RGB 640x640 input and raw [1,8,8400] output. Runs the model once on CPU. Filters confidence at 0.25 and applies class-aware NMS at IoU 0.5. Use a photo with several candidate boxes. Both timing reports measure Python NMS only, excluding inference, after three warmups. P95 is the 29th sorted sample of 30. Synthetic workload uses 225 overlapping boxes. Counts do not measure detection accuracy. Record Python version, CPU and input when comparing runs.

## Controlled CPU inference benchmark
From the repository root, install the optional lightweight benchmark dependencies:

    python -m pip install numpy pillow onnxruntime
    python benchmarks/inference_benchmark.py --repeats 3 --threads 1 --output benchmarks/results/local_cpu.json

Requires the upstream ONNX model in web/models and the included 12 sample JPEGs.
The runner warms up three times, processes each image three times, and measures
preprocessing, inference, postprocessing and pipeline latency independently.
The 0.10 threshold is assessed outside the timed 0.25 path, using the same output.
Counts are checked across repeats, but the samples have no labels for an accuracy
calculation. Inspect the committed audit_cpu.json for the development run and
compare only runs made under comparable hardware, runtime and workload settings.
