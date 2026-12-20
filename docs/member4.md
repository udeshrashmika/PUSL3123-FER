# Member 4 | Real-time facial expression recognition

**PUSL3123 · FER2013 · Expression Studio**

[Install and run](#16-installation-and-execution-guide) · [Controls](#17-application-controls) · [Benchmarks](#13-experimental-benchmark-results) · [Limitations](#19-experimental-limitations)

## 1. Contribution overview

Member 4 built a Windows webcam application around the CNN selected by Member 3. Expression Studio detects faces, assigns temporary tracking IDs and displays seven expression scores for the selected face. It runs locally on the CPU using the published weights. The application requires neither the FER2013 image dataset nor a training run.

The final dashboard averaged **13.41 frames per second (FPS)** in the recorded session. Temporal smoothing reduced label changes by **53.10%** in a separate session. Live expression accuracy remains unmeasured.

## 2. Development environment

| Component | Tested configuration |
|---|---|
| Operating system and shell | Windows AMD64, Windows PowerShell 5.1 |
| Interpreter | Python 3.14.11 |
| Inference | PyTorch 2.16.0+cpu and Torchvision 0.29.2+cpu |
| Camera and display | opencv-python 5.1.0.95, integrated webcam, DirectShow |
| Image processing | NumPy 2.5.5 and Pillow 13.0.0 |
| Benchmark settings | 640 × 480 camera input, 416 px detector width in fast mode, two CPU threads |

The application uses the GUI-enabled OpenCV package. A separate OpenCV 4 experiment tested a Haar cascade as a secondary detector. The deployed path uses YuNet alone.

## 3. Application architecture

The entry point is `src/application/main.py`. It owns the event loop and passes each frame through these stages.

| Stage | Module | Output |
|---|---|---|
| Capture | `webcam.py` | Current camera frame |
| Detection | `face_detector.py` and `main.py` | Validated face boxes and landmarks in camera coordinates |
| Classification | `model_loader.py` and `emotion_predictor.py` | Seven scores per crop |
| Tracking | `face_tracker.py` | Current tracks with smoothed scores and boxes |
| Presentation | `display.py` | Dashboard image and actions for the event loop |

When detection returns no faces, the application updates the tracker with empty inputs, skips CNN inference and clears visible predictions immediately.

## 4. Frozen model integration

The application restores the Deeper CNN from the `augmentation` experiment. Member 3 selected epoch 31 using validation macro F1. The checkpoint contains 877,287 model parameters. The loader restores the state strictly, freezes the parameters and switches the model to evaluation mode.

| Selection field | Recorded value |
|---|---|
| Selection record | `results/selection/final_model.json` |
| Checkpoint | `checkpoints/augmentation/best_model.pth` |
| Validation images | 5,487 |
| Validation accuracy | 62.69% |
| Validation macro F1 | 0.579815 |
| Checkpoint SHA-256 | `e73b50cb2d60cd00c1fa1b4ddea94624f6239e92cb8e7e8166a6f3ac942e7e18` |

These scores describe the FER2013 validation partition. For the held-out test results and the development/test overlap audit, see `results/test/evaluation_summary.json` and `docs/member3.md`.

## 5. Webcam capture and resource management

The application attempts to open the camera at launch. The verified Windows sessions used DirectShow. Stopping the camera resets tracking, releases the device and clears the display. Starting it again begins a new tracking session.

If a camera read fails, the application releases the device and resets the tracker. Press **C** to retry. On exit, the application releases the camera, closes the OpenCV windows and prints session statistics. The final live diagnostic reported zero frame read failures and confirmed camera release.

## 6. YuNet face detection

The bundled detector is `src/application/assets/yunet/face_detection_yunet_2023mar.onnx`. Its licence is distributed in the same directory as `LICENSE`.

In fast mode, a 640 × 480 frame becomes 416 × 312 for detection. The application scales the minimum face size for this input and maps the detected box edges and landmarks back to the original coordinates. It crops the face from the full-resolution grayscale frame. Native mode bypasses detector resizing. A smaller detector input may reduce sensitivity to distant faces.

## 7. Facial expression preprocessing

The predictor follows the shared preprocessing in `src/data/preprocessing.py`. Each crop becomes a single grayscale channel, is resized to 48 × 48 with bilinear interpolation and is converted to a float32 tensor. With pixel values scaled to the interval [0, 1], normalization uses a mean and standard deviation of 0.5. Black maps to −1 and white to +1.

A batch of N faces has shape `(N, 1, 48, 48)`. Inference uses deterministic preprocessing. Random augmentation was confined to training.

## 8. CNN expression prediction

The predictor batches the detected crops and produces an output of shape `(N, 7)`. Softmax converts each row to seven scores in the frozen class order.

| Index | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Class | Angry | Disgust | Fear | Happy | Neutral | Sad | Surprise |

The predictor uses a confidence threshold of 0.40. **Uncertain** indicates low confidence for a detected face. **No face** indicates that the detector returned no usable face. Neither state adds a class to the CNN. A displayed percentage is a model score and does not establish the person's emotional state.

## 9. Multiple-face tracking

The tracker matches boxes across frames using intersection over union (IoU), calculated as the intersection area divided by the union area. It uses a minimum IoU of 0.30 and a maximum missed-frame setting of five. Each track has its own history. A short absence can preserve internal state while visible output clears immediately.

IDs are temporary labels within a session. They can change after occlusion, rapid movement or a camera restart. Synthetic tests exercised multiple tracks and independent histories. The reported live stabilization session observed at most one face at a time.

## 10. Temporal prediction stabilization

An exponential moving average combines each new probability vector with the previous smoothed vector. The probability update is `0.35 × current + 0.65 × previous`. Box smoothing uses a current-frame weight of 0.45. A switching margin of 0.08 limits changes between competing labels.

| Prompt | Comparable transitions | Raw changes | Smoothed changes |
|---|---:|---:|---:|
| Neutral | 224 | 56 | 23 |
| Smile | 237 | 55 | 35 |
| Return to neutral | 154 | 34 | 10 |
| **Total** | **615** | **145** | **68** |

The change rate fell from 23.58% to 11.06%. The relative reduction was `(145 − 68) / 145 × 100 = 53.10%`. Uncertain predictions increased from 165 to 173 out of 618 predictions. Smoothing can delay a genuine expression change.

![Label changes by prompt before and after smoothing](../results/application/prediction_stability.png)

[Stabilization records](../results/application/stabilization_results.csv)

## 11. Interactive dashboard

The 1280 × 720 dashboard includes a camera preview, track labels, the selected face's score, seven class bars, camera controls and timing indicators. The selected badge and panel use the same score snapshot. The camera image and box positions update on every processed frame.

The panel normally refreshes at 200 ms intervals. Changes to the camera state, visible track IDs, selected track or displayed label trigger an immediate refresh. Bar lengths ease toward new values. The on-screen FPS is a rolling estimate, while the terminal reports average active FPS for the session.

## 12. CPU performance optimization

The application supports detector downscaling, CPU thread selection and reuse of the dashboard background. A temporary experiment replaced live event waiting with non-blocking polling. That session averaged 11.06 FPS, below the preceding 13.37 FPS session. The final application retained the original event handling.

| Final dashboard stage | Mean (ms) | 95th percentile (ms) |
|---|---:|---:|
| Camera read | 0.60 | 1.01 |
| YuNet detection | 24.74 | 45.59 |
| CNN when used | 11.22 | 27.84 |
| Dashboard rendering | 11.65 | 34.29 |
| Display and events | 25.20 | 40.00 |

Display processing and YuNet accounted for the largest mean stage times. The application reports stage timings for up to the most recent 1,800 active frames. This run contained 862 frames. Each percentile belongs to one stage, so the percentiles cannot be added to estimate end-to-end latency.

![Mean and 95th percentile stage times in milliseconds](../results/application/processing_time_comparison.png)

## 13. Experimental benchmark results

| Dashboard session | Frames | Predictions | Average active FPS |
|---|---:|---:|---:|
| Basic dashboard | 1,592 | 624 | 16.59 |
| Initial premium dashboard | 189 | 189 | 6.99 |
| First optimization | 374 | 369 | 13.37 |
| Temporary polling trial | 436 | 436 | 11.06 |
| Final premium dashboard | 862 | 862 | 13.41 |

The final premium session gained 6.42 FPS over the initial premium session and fell 1.59 FPS short of the 15 FPS engineering target. The basic dashboard recorded the highest average FPS and processed fewer predictions per frame. Session lengths and workloads varied, so these observations cannot isolate the contribution of any single change.

![Average active FPS across five dashboard sessions](../results/application/dashboard_fps_comparison.png)

[Benchmark comparison](../results/application/benchmark_comparison.csv) · [Performance summary](../results/application/performance_summary.json)

## 14. Face detection verification

The timed diagnostic used scheduled face-present, background and recovery phases. The participant followed on-screen prompts. In the integrated run the detector reported a face in 381/381 face-present frames and 299/299 recovery frames.

| Background test | Detection frames | Observed rate | 2% maximum target |
|---|---:|---:|---|
| Integrated live diagnostic, 30 s | 69/598 | 11.54% | Missed |
| Independent detector-only test, 60 s | 0/1,194 | 0.00% | Met |

All 69 detections in the integrated background phase occurred consecutively and produced predictions. The application also recorded **zero stale outputs** when the detector returned no faces. These checks answer different questions. Clearing an empty detection cannot correct a false detection.

The simplified live diagnostic averaged 19.69 FPS with CNN inference enabled. The detector-only run averaged 19.90 FPS. Neither measures full-dashboard performance. The cause of the 69-frame streak remains unresolved. The second run does not invalidate the first.

[Detection verification records](../results/application/detection_verification.csv)

## 15. Automated regression testing

Run from the repository root after installing the application environment in Section 16. These suites use synthetic inputs and the bundled model assets. They do not require a webcam or training data.

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_member4.py" -v
& .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_dashboard.py" -v
```

| Suite | Coverage | Recorded result |
|---|---|---:|
| Frame processing | Coordinate mapping, resizing, native crops and lost-face handling | 4/4 |
| Panel behavior | Score synchronization, video refresh and uncertain labels | 3/3 |
| Runtime | Checkpoint identity, normalization, batch equivalence, predictor and blank-frame handling | 5/5 |
| Dashboard | Rendering, controls, selection, stale output, skipped inference and batching | 8/8 |

All 20 application tests passed together in 8.115 seconds at commit `d9af869`. A separate clean installation passed 19 checks, including the eight dashboard tests. Those checks overlap with this suite. The other members' training and evaluation tests have separate dependencies and data requirements.

## 16. Installation and execution guide

Use Windows PowerShell with a 64-bit Python 3.14 installation. The tested version was 3.14.11. For an existing checkout containing Member 4's work, open the repository root and skip the clone commands.

```powershell
git clone --branch feature/realtime-application https://github.com/udeshrashmika/PUSL3123-FER.git
Set-Location .\PUSL3123-FER
```

After the application is merged into the default branch, a standard clone without the branch option is sufficient. For a new checkout, create an isolated environment. If an application environment already exists, reuse it without recreating it.

```powershell
python --version
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
& .\.venv\Scripts\python.exe -m pip check
```

Run the tests in Section 15. To start the dashboard with the recorded fast-mode settings, run the following command. The camera opens at launch.

```powershell
& .\.venv\Scripts\python.exe -m src.application.main --fast --threads 2
```

Omit `--fast` to use the native detector input. The supported thread counts are 1, 2, 3 and 4. The default is 2. The training requirements are separate. No CUDA installation is needed for this application setup.

| Symptom | Action |
|---|---|
| Camera cannot open | Close competing camera applications, check Windows camera permissions and press C to retry. |
| Missing model or fingerprint mismatch | Check the branch and restore the trusted checkpoint matching Section 4. Keep integrity checks enabled. |
| No display window | Use a graphical desktop and verify that the environment contains the GUI-enabled OpenCV package. |
| Distant face missed in fast mode | Try the same scene without `--fast` and compare detection and FPS. |
| YuNet backend warning | The recorded runs continued successfully after the warning. Check the initialization result and blank-frame test before diagnosing a failure. |

## 17. Application controls

Give the dashboard window keyboard focus before using shortcuts.

| Action | Keyboard | Mouse |
|---|---|---|
| Stop or restart camera | C | Stop camera or Start camera |
| Cycle through visible faces | Tab | Click the expression analysis panel |
| Exit | Q or Esc | Exit or close the window |

For a quick manual check, start the camera, move out of view, return, toggle the camera and exit. Check that predictions clear when no face is detected and that the terminal reports `Camera released: True`.

## 18. Privacy and ethical considerations

The demonstrated application processes frames locally. The recorded diagnostics saved no images or video. The benchmark files contain aggregate measurements. Obtain consent from anyone who may appear in a demonstration and stop the camera when it is no longer needed.

Expression labels describe patterns learned from FER2013. A score cannot determine a person's feelings, intent or wellbeing. Avoid using the output to make consequential decisions about people. Keep screenshots with identifiable faces out of shared reports unless participants have agreed to their use.

## 19. Experimental limitations

- The reported sessions used one Windows setup. Other cameras, lighting conditions, processors and operating systems may behave differently.
- Phase labels came from prompts. No independent reviewer annotated every frame, and consecutive video frames are correlated. Frame counts do not represent independent participants.
- The background results varied across runs. Repeat the test in different scenes with independently checked face-presence labels before drawing broader conclusions.
- No live expression accuracy, demographic subgroup performance or real-world multi-face tracking accuracy was established. Stability and classification accuracy require separate evaluation.
- The dependency file pins five direct packages. Some indirect package versions differed between the original and clean environments. Both passed the recorded compatibility checks.

## 20. Contribution files and completion status

| Path | Contribution |
|---|---|
| `src/application/` | Configuration, loader, webcam, detection, prediction, tracking, rendering and entry point |
| `src/application/assets/yunet/` | Detector weights and licence |
| `requirements-app.txt` | CPU application dependencies |
| `tests/test_member4.py` and `tests/test_dashboard.py` | 20 automated application checks |
| `results/application/` | Three CSV records, one JSON summary and three figures |
| `docs/member4.md` | Technical record and user guide |

The dashboard, runtime requirements, regression tests and benchmark files were published on `feature/realtime-application`. The benchmark records were transcribed from console logs. The application reuses the frozen checkpoint without retraining. The remaining performance and detection limitations are recorded in Sections 13–14.
