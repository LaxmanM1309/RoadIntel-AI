# RoadIntel technical audit and reproducibility notes

## Rationale and authorship

This fork extends [road-hazard](https://github.com/VivekVagale/road-hazard), written by Vivek Vagale. The upstream MIT source notice is preserved. Training, dataset preparation, pretrained YOLO11n, sample photographs, browser detection, geotagging and original model quality metrics come from upstream. RoadIntel is an AI-assisted extension integrated, run and reviewed by Laxman M.

The actual ONNX file was inspected in ONNX Runtime during audit. Metadata records an AGPL-3.0 licence, one 640×640 RGB image input and four detection classes. Local file size: 10,607,022 bytes. SHA-256: a93a8e1735aaf6cd502d13be54684b6335eb8cca1eec270d053e43550531e1f9. Keep model weights and model-containing Docker images local unless redistribution terms have been addressed. The original sample images retain their RDD2022 CC BY 4.0 attribution.

## Changes made during audit

- Found a numerical sorting defect in the Python NMS reference: an intervening NaN score could keep a weaker detection ahead of a valid higher-confidence detection. The new regression expects index 2 and the old implementation returned index 0. Filter invalid boxes and scores before stable sorting.
- Extracted the browser's class-aware NMS into the testable inspection module and share 13 JSON fixtures between Python and JavaScript. This now directly tests the actual browser suppression function, while the benchmark still times the standalone Python NMS.
- Preserve the live application's IoU threshold (0.45). Correctness fixtures use 0.50 to exercise the exact boundary.
- Added a CPU inference benchmark with fixed repeats, separate timing stages, prediction count comparisons at confidence 0.25 and 0.10, model hash and runtime metadata.
- Clear export state when switching sources, reject obsolete detection completions using a generation token, and render filename-derived status text safely. These changes reduce stale results; rapid overlapping camera/media permission operations still deserve broader integration testing.
- Clarified pipeline timing labels, operating instructions, model licensing and attribution.

## Verification

| Verification | Before audit (user laptop) | After audit (Linux development) |
|---|---|---|
| Python suite | 14 passed | 15 passed |
| JavaScript suite | 16 passed | 29 passed |
| Combined automated tests | 30 passed | 44 passed |
| NMS reference cases | 12/12 | 13/13 |
| Class-blind baseline | 10/12 previously measured | 11/13 |
| ONNX model | User downloaded and ran in browser | Actual model ran on CPU |
| Live browser / Docker | User verified prior version | Updated Chromium browser smoke test passed; Docker rebuild pending locally |
| GitHub Actions | Configured | Hosted CI pending push |

The earlier Windows synthetic benchmark returned 225 candidate boxes, 32 retained, 30 measured trials, 1.8722 ms median and 1.9902 ms p95. This is a timed synthetic test of the standalone Python NMS reference, with no end-to-end inference claim. The current code adds one more correctness fixture and moves validation before sorting, so rerun it to measure the current revision.

The current synthetic development run is in [audit_nms.json](../benchmarks/results/audit_nms.json) (median 2.839 ms, p95 3.453 ms, 225 boxes, 30 trials). The intentionally incorrect result is in [audit_baseline.json](../benchmarks/results/audit_baseline.json).

The audit CPU benchmark is in [audit_cpu.json](../benchmarks/results/audit_cpu.json). It used 12 upstream sample images, three warmups and three measured runs per image on Linux with ONNX Runtime 1.32.0 and one intra-op CPU thread. Stage medians and p95 are calculated independently. The pipeline latency includes preprocessing, inference and Python postprocessing at confidence 0.25. The alternate confidence test and browser rendering are excluded.

| Stage | Median (ms) | P95 (ms) |
|---|---:|---:|
| Preprocessing | 17.231 | 38.385 |
| ONNX CPU inference | 130.631 | 234.929 |
| Postprocessing | 0.433 | 1.332 |
| Entire measured pipeline | 151.000 | 264.408 |

Estimated measured pipeline throughput was 6.344 images/s. Prediction counts were stable across repeats for all 12 images. Across the 12 distinct images the model produced 133 candidates and retained 30 at confidence 0.25, versus 450 candidates and 56 retained at 0.10. These counts are not detection quality metrics. There are no ground-truth labels accompanying these samples.

Updated Chromium smoke test: sample 01 detected two potholes and exported a matching two-row CSV (confidence 0.5034 / 0.3716). Sample 02 detected one object. Changing confidence to 0.10 updated the results, and Reset cleared the timing display. No JavaScript page errors were reported. The smoke test used reduced-motion mode; camera, video, normal scan animation and social sharing were not exhaustively tested.

Earlier browser verification on Windows demonstrated the inspection dashboard, 33 recent detections, approximately 409 ms rolling median, 532 ms p95, and successful per-frame CSV export. The submitted CSV example had one predicted pothole, confidence 0.1993, area coverage 24.6466%, classified High by the heuristic. The user observed multiple apparent water-filled potholes that were missed at the default confidence; this is a qualitative failure case, not labelled evaluation data.

## Technical limitations

- The detector's actual accuracy is limited by upstream data coverage and training. No retraining or mAP improvements were performed by RoadIntel. Lowering confidence can admit false positives.
- Image coverage is not a measure of physical depth, damage area in metres or safety risk; the box and perspective may be misleading.
- Pipeline estimates are environment-specific and do not include rendering or video capture.
- Current inspection exports describe the most recently completed frame; they are not deduplicated reports across a video.
- The NMS runner executes local Python modules directly. Use trusted candidates only. Its fixtures are public regression cases, not a secure hidden-test benchmark. A full AI-agent evaluation would need an isolated runner, hidden tests and evaluation of actual generated solutions.
- Docker hosts the static application; it does not perform inference in the container. The audit environment has no Docker engine, so re-build and verify the updated image locally. The updated app passed an actual headless Chromium smoke test using the same ONNX Runtime Web 1.20.1 assets served from a local cache because direct CDN requests failed in the audit browser.
- GitHub Actions configuration is present, but the audit does not assert a successful hosted workflow run.

## Technical Interview Cheat Sheet

| Question | Answer |
|---|---|
| Why use class-aware NMS? | Two overlapping objects of different classes should be retained; suppress same-class duplicates above the IoU threshold. |
| How is IoU calculated? | Intersection area divided by union area. |
| Why validate before sorting? | Comparisons with NaN do not produce a reliable total order; filter nonfinite values before sorting. |
| What is the NMS time complexity? | Sorting is O(n log n), then worst-case pairwise comparison is O(n²); auxiliary space O(n). |
| How did you test NMS? | Shared fixture cases are applied to both Python and the live browser's JavaScript NMS, with exact expected indices. |
| Why use an intentionally flawed baseline? | It demonstrates that test cases detect a specific incorrect behavior. |
| What is P95 latency? | The nearest-rank 95th percentile of observed latency samples. |
| Why three warmups and repeated trials? | Warmups reduce initialization effects; repetition captures variation. |
| Why run two confidence thresholds on the same model output? | It isolates the threshold's effect on prediction counts from model execution differences. |
| Does a larger count prove improved recall? | No; ground-truth labels are required to distinguish true and false positives. |
| Does severity mean physical road damage severity? | No. It is a visual box-area heuristic. |
| What is ONNX? | Portable model graph representation used here for CPU and browser inference. |
| What does Docker do here? | Provides a reproducible static HTTP server for web assets. |
| What is CI? | Automated test execution on pushes and pull requests. |
| What did you personally contribute? | Explain how you integrated the AI-assisted extension, ran benchmarks and tests, investigated missed detections and verified deployment. Be clear about inherited code and model. |
