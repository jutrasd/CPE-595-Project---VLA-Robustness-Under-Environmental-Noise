# Final Plan — build order for the final submission

This replaces the remaining milestones in `docs/MVP_PLAN.md`. M0–M3 are done and stay as they are. Read `CLAUDE.md` for context, constraints and contracts. We have about one week, so build only what's below, in this order.

## Scope change (decided by the team)

- **Dropped (time):** M5 ACT training, the ACT vs. SmolVLA comparison, per-camera isolation, and the augmentation experiment. They become **future work** in the report.
- **New ML component:** a **degradation detector**, a small CNN we train ourselves that takes one camera image and predicts (a) corruption type and (b) severity. It runs inside the app.
- **App:** the Streamlit app now has four parts: corruption slider, results, sample rollouts, and the detector ("Check an image"). It's deployed at a public URL.

**Why the detector is the right ML piece:** it trains in minutes on our laptop, needs no manual labels (`corrupt()` labels every image for free), runs on CPU in the hosted app, and turns the app from a results viewer into a tool: an engineer uploads a frame from their robot's camera and gets an estimated degradation type, severity and the risk level from our SmolVLA results.

**Done for the final means:** F1–F4 complete. Nothing else.

---

## F1 — Detector dataset (owner: William)

1. Extract clean frames from the **clean-baseline rollouts we already have** (agentview and wrist). Save them at native resolution (256×256) under `data/detector/clean/` (gitignored), with the task_id in each filename. About 2,000–5,000 frames is plenty; take every few steps rather than every frame. If saved videos aren't enough, rerun a few clean episodes with frame saving, but don't run new sweeps.
2. **Split by task, not by frame.** Frames from the same episode are near-duplicates, so a random split leaks. Use tasks 0–6 for train, 7 for validation, and 8–9 for test. Record the split in `docs/SETUP_NOTES.md`.
3. Labels: `kind` in {none, motion_blur, defocus_blur, low_light, fog} and `severity` 0–5 (`none` always has severity 0).
4. Training applies corruptions **on the fly** (a random kind and severity per image, with `none` about 20% of the time), so the training set is effectively unlimited. Validation and test sets are **fixed**: precompute every image × every (kind, severity) once with a fixed seed and save them, so metrics are reproducible.
5. Corrupt at native resolution first, then resize for the model. The severity parameters were tuned at 256×256.

**Done when:** the three splits exist, counts are logged, and a 5×6 grid of validation samples looks right.

## F2 — Train and evaluate the detector (owner: Danny)

`src/detector.py` and `scripts/train_detector.py`:

- **Model:** torchvision ResNet-18 with ImageNet weights, input 224×224, with two output heads: `kind` (5 classes) and `severity` (6 classes). Loss is the sum of two cross-entropies. This is transfer learning, it's simple, and it's fast. Don't design a custom architecture.
- **Training:** Adam, lr 1e-4, batch 32, about 5–10 epochs, on the laptop GPU (Colab if needed). Log train and validation loss and accuracy per epoch, and keep the checkpoint with the best validation loss.
- **Evaluate once on the test split** with `scripts/eval_detector.py`:
  - kind accuracy and a 5×5 confusion matrix (`results/detector/confusion_kind.png`)
  - severity exact accuracy and **within-±1 accuracy**, overall and per kind (adjacent severities look alike, so ±1 is the fair headline)
  - training curves (`results/detector/curves.png`)
  - a chance baseline for comparison (20% for kind, 1/6 for severity)
  - all numbers in `results/detector/metrics.json`
- **Out-of-distribution check (added after F2 by team decision):** every `libero_object` task shares one scene, so test accuracy only measures our scene. Rerun the 10 clean `libero_spatial` tasks (init state 0, same seeds, a different scene), build one fixed set (every frame × every (kind, severity)), and evaluate it once with `scripts/eval_detector.py --split ood_libero_spatial`. Report it next to the test numbers as the expected accuracy on unfamiliar scenes. Don't tune on it.
- Save weights to `models/detector.pt`. ResNet-18 is about 45 MB, under GitHub's 100 MB limit, so commit it.

**Contract (the app codes against this):**

```python
# src/detector.py
def load_detector(path: str = "models/detector.pt") -> "torch.nn.Module": ...
def predict(model, image: np.ndarray) -> dict:
    """image: HxWx3 uint8 RGB, any size. Returns
    {"kind": str, "kind_probs": {kind: float}, "severity": int, "severity_probs": [float]*6}.
    Runs on CPU."""
```

**Done when:** test metrics and plots exist and are clearly above chance. If kind accuracy is low, look at the confusion matrix before changing anything; defocus vs. motion blur at severity 1 is the expected confusion.

**Diagnostics to report (course framework):** high training loss means an optimization problem; low training loss with high validation loss means overfitting (add more data variety or stop earlier). Choose epochs on validation, and touch the test split once.

## F3 — Streamlit app, deployed (owner: Jagger; start on day 1 with the parts that don't need the model)

`app/streamlit_app.py`, with one tab per part:

1. **Explore corruptions:** pick a sample LIBERO frame, choose a corruption, and drag a severity slider to see the image update live (uses `src/corruptions.py`).
2. **Results:** the SmolVLA degradation plot and the success table with CIs from `results/summary.csv`, plus the 3–4 key findings in plain words.
3. **Rollouts:** 3–4 short clean vs. corrupted mp4s from `app/assets/` (pick ones where the corruption visibly causes failure).
4. **Check an image (the ML feature):** upload an image or pick a sample, then show the predicted type and severity with probability bars and a **risk readout** from our SmolVLA results:
   - Look up measured success for (kind, severity) in `results/summary.csv`. Severities 2 and 4 weren't run, so use the nearest measured severity and say so.
   - Risk: success ≥ 70% → Low, 40–70% → Medium, below 40% → High; `none` → Low.
   - Caption: "Estimated from simulation results for SmolVLA on LIBERO; relative risk, not a guarantee for your robot."
5. **About:** problem, method, pipeline diagram, detector metrics, limitations, team, and a repo link.

**Deployment:**

- Use Streamlit Community Cloud from the public GitHub repo (Hugging Face Spaces as a fallback).
- The app has its own `app/requirements.txt` with streamlit, numpy, opencv-python-headless, pandas, matplotlib, pillow, torch and torchvision (CPU). **No LeRobot or MuJoCo.**
- Check Streamlit's docs for where it looks for the requirements file and how to get the CPU-only torch wheel.
- Make `src/` importable from the app (a small `sys.path` insert at the top of the app is fine).
- Cache the model with `@st.cache_resource` so it loads once.

**Done when:** the public URL works on a phone, the slider is smooth, and an upload returns a prediction in a few seconds.

## F4 — Submission package (owners: Jagger leads; everyone writes their own part)

- [ ] **README.md:** what it is, the live URL, setup (sim environment and app separately), usage, repo layout, results summary, and **the AI tools used and how** (course requirement)
- [ ] `requirements.txt` (full environment) and `app/requirements.txt` (app only)
- [ ] **Problem statement** (1–2 pages): the problem, evidence, why AI, societal impact
- [ ] **Project description** (5–10 pages): approach, pipeline, corruption design, SmolVLA results, detector design and metrics, how we used AI dev tools, challenges and solutions, limitations, future work (ACT, augmentation, per-camera, driving)
- [ ] **Architecture diagram:** simulation pipeline (offline) → results + detector weights → Streamlit app (online)
- [ ] **Demo video, 2–5 minutes**, as a backup to the live URL: slider → results → rollouts → upload an image and check it
- [ ] **Final 10-minute pitch** slides

---

## Suggested week

| Day | Danny | William | Jagger |
|---|---|---|---|
| 1 | Detector code skeleton | F1 frame extraction and splits | App skeleton: slider + results; first deploy |
| 2 | F2 training | F1 fixed val/test sets, sample grid | Rollouts tab, About tab |
| 3 | F2 evaluation and plots | Risk lookup from summary.csv | Check-an-image tab with a stub `predict` |
| 4 | Hand `models/detector.pt` to the app | Detector metrics write-up | Wire in the real model, redeploy |
| 5 | Report: detector + methods | Report: results + corruptions | Demo video, README |
| 6 | Pitch slides (all) | | |
| 7 | Rehearse, fix bugs, **feature freeze** | | |

The app should be deployed on day 1, even half-empty, so deployment problems surface early rather than the night before.
