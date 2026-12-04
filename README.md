# VLA Robustness Under Visual Degradation

**CPE 595 Applied Machine Learning, Stevens Institute of Technology (Dr. Tao Han).** Team: Danny, William and Jagger.

**Live app:** https://robosight.streamlit.app

Robot manipulation policies see the world through cameras, and real cameras blur, lose light and fog up. This project asks two questions:

1. **How does a vision-language-action (VLA) robot policy fail as its camera images degrade?** We ran SmolVLA in the LIBERO simulator and corrupted both camera images with motion blur, defocus blur, low light and fog, each at graded severities, and measured task success.
2. **Can a small trained model recognize the degradation from a single image?** We trained a ResNet-18 detector that predicts the corruption type and severity, so an engineer can tell when a camera feed is in the danger zone.

The app lets you drag a severity slider over real simulator frames, see SmolVLA's results, watch clean vs. corrupted rollouts, and upload an image to get the detector's estimate and a risk level drawn from our results.

## Results at a glance

**SmolVLA** (pretrained `HuggingFaceVLA/smolvla_libero`), LIBERO-Object, 20 episodes per setting (10 tasks × 2 starting states, with the same seeds in every setting). Success rate with a 95% Wilson confidence interval:

| Corruption | Severity 1 | Severity 3 | Severity 5 |
|---|---|---|---|
| None (clean) | 85% [64–95] | | |
| Motion blur | 40% [22–61] | 15% [5–36] | 0% [0–16] |
| Defocus blur | 75% [53–89] | 25% [11–47] | 0% [0–16] |
| Low light | 90% [70–97] | 80% [58–92] | 0% [0–16] |
| Fog | 80% [58–92] | 65% [43–82] | 30% [15–52] |

- At severity 5, every corruption is below clean.
- Motion blur is the only corruption already below clean at severity 1, with non-overlapping confidence intervals, even though the blur is hard to see.
- Low light is not distinguishable from clean through severity 3, then collapses to 0% at severity 5.

**Degradation detector** (ResNet-18, ImageNet weights, two heads):

| Test set | Images | Type | Severity (exact) | Severity (within 1) |
|---|---|---|---|---|
| Held-out tasks, training scene (LIBERO-Object tasks 8–9) | 15,456 | 99.95% | 99.66% | 100% |
| Unfamiliar scene (LIBERO-Spatial) | 18,438 | 91.5% | 58.1% | 87.5% |
| Chance | | 20% | 16.7% | |

In an unfamiliar scene, the detector still identifies the corruption type well, but it tends to rate severity about one level too high. Full numbers, plots and caveats are in [`results/`](results/) and [`docs/SETUP_NOTES.md`](docs/SETUP_NOTES.md).

## How it works

```
Offline (laptop GPU)                                              Online (Streamlit app, CPU)
LIBERO simulator ──camera images──> corrupt() ──> SmolVLA ──actions──> back to simulator
        │                                             └──> success per episode ──> results/summary.csv ──┐
        └──> clean frames ──> corrupt() labels them ──> train ResNet-18 ──> models/detector.pt ──────────┴──> app
```

The simulator and SmolVLA run offline only. The deployed app shows the precomputed results and runs only the detector.

## Repository layout

| Path | What it holds |
|---|---|
| `app/` | Streamlit app (`streamlit_app.py`), its own `requirements.txt`, sample frames and rollout videos |
| `src/` | `corruptions.py` (the four corruptions), `evaluate.py` (episode loop, resumable CSV), `stats.py` (Wilson CIs), `detector_data.py` and `detector.py` (detector data and model), `risk.py` (risk lookup) |
| `scripts/` | Command-line entry points: smoke test, sweeps, plots, frame grid, detector data, training and evaluation |
| `configs/` | Sweep definitions: clean baseline and the corruption sweep |
| `results/` | Per-episode CSVs, `summary.csv`, plots and detector metrics (committed) |
| `models/detector.pt` | Trained detector weights (45 MB) |
| `tests/` | pytest suite |
| `docs/` | `FINAL_PLAN.md` (build plan), `SETUP_NOTES.md` (verified setup facts, commands, gotchas, all numbers), `MVP_PLAN.md` (earlier plan), `midterm_report.md` |
| `notebooks/` | Placeholder Colab runner (unused) |

## Setup

There are two separate environments. **Most people only need the app environment.**

### Option A: the app (CPU, no simulator)

Python 3.12. The pinned torch and torchvision links in `app/requirements.txt` are CPU wheels for Python 3.12 on Linux x86_64:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r app/requirements.txt
```

On macOS or Windows, install CPU `torch==2.11.0` and `torchvision==0.26.0` for your platform from [pytorch.org](https://pytorch.org/get-started/locally/) first, then install the remaining lines of `app/requirements.txt`.

**Deploying to Streamlit Community Cloud:** create an app from this repo with branch `main` and main file `app/streamlit_app.py`, and choose **Python 3.12** under Advanced settings. The Python version can only be set when the app is created. The default when we deployed was 3.14, which the pinned torch wheels don't support. Community Cloud finds `app/requirements.txt` because it sits next to the main file.

### Option B: the full simulation and training environment

Needed only to rerun the experiments. It requires Linux with an NVIDIA GPU (we used an RTX 3050 Ti Laptop GPU with 4 GB). No system CUDA install is needed: the torch wheels bundle CUDA 12.8.

```bash
conda create -y -n vla python=3.12
conda activate vla
pip install -r requirements.txt
```

`requirements.txt` pins torch, LeRobot 0.6.1 with its LIBERO and SmolVLA extras, and the analysis libraries. OpenCV and PyYAML come in through LeRobot and LIBERO. The first run downloads the SmolVLA checkpoint (about 1.2 GB) from Hugging Face, and LIBERO's assets.

Notes:

- Scripts set `MUJOCO_GL=egl` for headless rendering and pick a rendering device automatically. They prefer an integrated (non-NVIDIA) hardware GPU, because that is what rendered our results, and the renderer changes trajectories. See the EGL gotcha in `docs/SETUP_NOTES.md`.
- If other software sets `PYTHONPATH` or `LD_LIBRARY_PATH` (ROS does), run commands as `env -u PYTHONPATH -u LD_LIBRARY_PATH python ...`.

## Usage

### Run the app

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

It has five tabs:

1. **Explore corruptions:** pick a frame and a corruption, then drag the severity slider. Shows SmolVLA's measured success at that setting.
2. **Results:** the degradation plot, the key findings and the full success table with confidence intervals.
3. **Rollouts:** the same episode clean (success) and with motion blur at severity 1 (failure).
4. **Check an image:** upload an image, or pick a sample and corrupt it. Shows the predicted type and severity with probability bars, and a risk level: success ≥ 70% Low, 40–70% Medium, below 40% High. Severities 2 and 4 weren't run, so they use the nearest measured severity, rounding up.
5. **About:** method, pipeline diagram, detector accuracy, limitations and team.

To use the detector from Python:

```python
from src.detector import load_detector, predict
model = load_detector("models/detector.pt")
predict(model, image)  # image: HxWx3 uint8 RGB, any size
# -> {"kind": "fog", "kind_probs": {...}, "severity": 3, "severity_probs": [...]}
```

### Reproduce the experiments

All commands run from the repo root in the `vla` environment. Sweeps append one CSV row per episode and resume where they stopped.

| Step | Command | Time on our laptop |
|---|---|---|
| Smoke test: one clean episode, saves a video | `python scripts/smoke_test.py` | about 1 min |
| Look at the corruptions (every kind × severity) | `python scripts/frame_grid.py` | seconds |
| Clean baseline (20 episodes) | `python scripts/run_sweep.py configs/clean_baseline.yaml` | about 5 min |
| Corruption sweep (240 episodes) | `python scripts/run_sweep.py configs/mvp_sweep.yaml` | up to about 2 h |
| Summary table and plot | `python scripts/plot_results.py` | seconds |
| Detector frames: rerun the 20 clean episodes | `python scripts/extract_clean_frames.py` | about 6 min |
| Detector train/val/test sets | `python scripts/build_detector_sets.py` | about 2 min |
| Train the detector | `python scripts/train_detector.py` | about 9 min |
| Evaluate once on the test split | `python scripts/eval_detector.py` | about 1 min |

The unfamiliar-scene (LIBERO-Spatial) check and the long-sweep command (memory-capped, survives closing the terminal) are in `docs/SETUP_NOTES.md`.

### Run the tests

```bash
python -m pytest                                  # vla environment: everything except the app
.venv/bin/python -m pytest tests/test_app.py      # app environment (pip install pytest first)
```

## AI tools used

We used **Claude Code** (Anthropic's coding agent, running Claude Opus 5.5) throughout the project, directed by the team. The research question, scope changes, experiment design choices and final judgment on results were ours. Claude did most of the implementation and much of the documentation.

**How we used it:**

- **Environment setup:** installing LeRobot and LIBERO, finding the SmolVLA checkpoint and camera keys, and diagnosing headless rendering. Findings were recorded in `docs/SETUP_NOTES.md`.
- **Code:** it wrote most of `src/`, `scripts/`, `tests/` and the Streamlit app, following the plans and contracts in `CLAUDE.md` and `docs/`.
- **Running experiments:** baselines, the corruption sweep, detector data extraction, training and evaluation, with checks such as reproducing baseline outcomes before trusting new runs.
- **Analysis and writing:** computing statistics, plotting, and drafting `docs/SETUP_NOTES.md`, `docs/midterm_report.md` and this README.

**How we kept it honest:**

- `CLAUDE.md` gives it the project's rules, and requires it to ask before GPU driver installs, large downloads, contract changes or long GPU jobs.
- We had it verify claims against the repo (recomputing every success rate and confidence interval from the raw CSVs), and we called a difference real only when confidence intervals don't overlap.

**Mistakes it made that we caught and fixed:**

- A memory leak in the first sweep crashed the run.
- Camera panels were swapped in saved videos.
- In early write-ups it overstated results that the confidence intervals didn't support.
- After a reboot, rendering silently moved to a different GPU, which changed trajectories. Comparing step counts with the baseline exposed it.

All of these are documented in `docs/SETUP_NOTES.md`. Commits that Claude helped write carry a `Co-Authored-By: Claude` line.

## Limitations and future work

**Limitations:**

- Simulation only: there is no physical robot, and the corruptions are synthetic.
- One policy on one LIBERO suite, with 20 episodes per setting, so many differences fall within the confidence intervals.
- The detector is reliable in its training scene, weaker in a new scene, and untested on real camera images.

**Future work:**

- a vision-only baseline policy (ACT) for comparison
- training with corruption augmentation
- corrupting one camera at a time
- driving simulators

## Acknowledgements

- [LeRobot](https://github.com/huggingface/lerobot) for the LIBERO environment and policy code.
- [LIBERO](https://libero-project.github.io/) for the benchmark.
- [SmolVLA](https://arxiv.org/abs/2506.01844) and the `HuggingFaceVLA/smolvla_libero` checkpoint.
