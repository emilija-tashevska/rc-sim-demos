| Method | Room | View | Images | Matched / GT | XY median / p95 mm | Kind accuracy | Head direction | Nut yaw MAE ° | Missed | False | Failed images | CPU p95 ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scripted | industrial_bay | closeup | 6 | 13 / 13 | 2.88 / 21.85 | — | 100.0% (n=4) | 6.20 (n=5) | 0 | 6 | 0 | 15.85 |
| scripted | industrial_bay | survey | 2 | 11 / 12 | 7.53 / 17.50 | — | 100.0% (n=2) | 15.68 (n=5) | 1 | 0 | 0 | 15.37 |
| scripted | office | closeup | 6 | 9 / 10 | 7.09 / 27.21 | — | 100.0% (n=1) | 8.58 (n=2) | 1 | 8 | 0 | 16.81 |
| scripted | office | survey | 2 | 8 / 11 | 9.07 / 38.20 | — | 100.0% (n=2) | 11.13 (n=2) | 3 | 0 | 0 | 18.66 |
| scripted | real_cell | closeup | 6 | 16 / 17 | 7.75 / 15.21 | — | 100.0% (n=2) | 8.38 (n=3) | 1 | 7 | 0 | 23.15 |
| scripted | real_cell | survey | 2 | 8 / 9 | 14.71 / 29.72 | — | 100.0% (n=2) | 6.48 (n=1) | 1 | 0 | 0 | 13.76 |
| scripted | workshop | closeup | 6 | 23 / 28 | 6.83 / 24.77 | — | 83.3% (n=6) | 7.33 (n=10) | 5 | 4 | 0 | 20.79 |
| scripted | workshop | survey | 2 | 8 / 12 | 14.37 / 30.13 | — | 100.0% (n=3) | 10.47 (n=3) | 4 | 0 | 0 | 29.58 |

One-to-one matching within 50 mm of the true body origin; position/orientation/class metrics use matched detections. Missed and false counts are reported separately, so accuracy cannot conceal recall. Kind means exact size class; the scripted baseline has no kind output (—). Head direction is correct within 90° for nonvertical bolts. Nut yaw MAE is modulo 60°, evaluated only for flat nuts. Failed YOLO frames count all visible truth objects as missed; no scripted fallback is included in YOLO results. Survey and close-up results are separate because the baseline's robot mask is survey-specific. Side views, when requested, use recorded true calibration and have no scripted comparison. CPU latency excludes JPEG loading and three warm-ups; includes both networks, association and projection.

YOLO measurements pending training; --baseline-only does not fabricate detector results.

```json
{
  "split": "val",
  "seeds": [
    0
  ],
  "images": 32,
  "machine": "macOS-26.5.1-arm64-arm-64bit",
  "processor": "arm",
  "opencv_threads": 10,
  "onnx_intra_op_threads": null,
  "weights": null,
  "load_ms": null,
  "warmup_three_images_ms": null,
  "latency_p95_ms": null,
  "latency_limit_ms": 100,
  "latency_pass": null
}
```
