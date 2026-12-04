# Setup notes

Verified facts for this project. Last updated 2026-11-28 (M0-M3 done; F1 detector dataset built and F2 detector trained, see below).

## Status

All M0 checks pass:

| M0 check | State |
|---|---|
| Repo skeleton | Done |
| LeRobot + LIBERO installed | Done, CUDA torch |
| Checkpoint found, published rates recorded | Done (the checkpoint choice is provisional, see below) |
| `torch.cuda.is_available()` is True | True, RTX 3050 Ti Laptop GPU, 4096 MiB |
| One clean episode on GPU, video saved | Success at step 74, `results/smoke_test/smoke_test.mp4` |
| Camera keys and image shape recorded | Done |

## Boot the right kernel

**The GPU only works under kernel `6.17.0-22-generic`.** The newest installed kernel, `7.0.0-38`, has no NVIDIA module, and it is what GRUB boots by default. After a normal reboot, `nvidia-smi` fails and `torch.cuda.is_available()` is False.

To select the right kernel, hold Shift or tap Esc at boot, then choose "Advanced options". Check with `uname -r`. Userspace driver: `580.126.09`, `nvidia-driver-580-open`.

The alternative, `sudo apt install linux-modules-nvidia-580-open-7.0.0-38-generic`, has not been applied. A dry run shows it also upgrades the driver to `580.178.04`, adds kernel `7.0.0-42`, and **removes** the `6.17.0-22` NVIDIA module.

## Environment

Conda env `vla`, Python 3.12.16 (LeRobot 0.6.1 requires >=3.12).

```bash
conda create -y -n vla python=3.12
conda activate vla
pip install -r requirements.txt
```

The env was actually built in two steps: CPU torch first, then `pip install "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" --index-url https://download.pytorch.org/whl/cu128`. `requirements.txt` was checked with `pip install --dry-run` against that env, not with a fresh install. The bundled CUDA runtime is 12.8; no system CUDA is needed.

| Package | Version |
|---|---|
| lerobot | 0.6.1 |
| torch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 |
| transformers | 5.5.4 |
| hf_libero | 0.1.4 |
| robosuite | 1.4.0 |
| mujoco | 3.8.1 |
| gymnasium | 1.4.0 |
| numpy | 2.2.6 |

**Run commands with ROS removed from the environment.** This machine sources ROS Jazzy, which sets `PYTHONPATH` and `LD_LIBRARY_PATH` to system locations:

```bash
env -u PYTHONPATH -u LD_LIBRARY_PATH ~/anaconda3/envs/vla/bin/python scripts/smoke_test.py
```

The command uses all defaults: `HuggingFaceVLA/smolvla_libero`, `libero_spatial` task 0, seed 1000, GPU.

## Checkpoints

Two official-looking SmolVLA LIBERO checkpoints exist. Neither model card publishes a success rate.

| | `HuggingFaceVLA/smolvla_libero` | `lerobot/smolvla_libero` |
|---|---|---|
| Commit | `6721902bc4d6` | `a24f1f380461` |
| Weights file | 1.2 GB | 0.9 GB (mostly BF16) |
| Image keys | `image`, `image2` | `camera1`, `camera2` |
| `n_action_steps` | 1 | 50 |
| VLM | `SmolVLM2-500M-Instruct` | `SmolVLM2-500M-Video-Instruct`, 16 layers |
| Training info | No `train_config.json` | `lerobot/libero`, 25k steps, batch 32 |
| Known score | 79/100 on Spatial, community report ([discussion](https://huggingface.co/HuggingFaceVLA/smolvla_libero/discussions/1)) | None found; used in LeRobot CI as a smoke test |
| Loads and steps in 0.6.1 | Yes | Yes |

**Using `HuggingFaceVLA/smolvla_libero`.** On the same 20 `libero_object` episodes at `n_action_steps=10`, it scored 17/20 and `lerobot/smolvla_libero` scored 18/20. That is well within noise, so there was no reason to switch.

**`n_action_steps=10` for all evaluation (team decision, 2026-11-07).** This overrides the checkpoint's default of 1 and is about 3x faster. The SmolVLA paper's Table 13 gives LIBERO averages of 80.3% at 1 step, 82.8% at 10, and 51.8% at 50. Every comparison must use the same value. The CSV has no column for it, so each sweep saves a `run_config.json`, and resuming with a different value is refused. `smoke_test.py` still uses the checkpoint's default unless you pass `--n-action-steps`.

## Published success rates

SmolVLA paper ([arXiv 2506.01844](https://arxiv.org/abs/2506.01844)), Table 2, 10 trials per task:

| Model | Spatial | Object | Goal | Long | Avg |
|---|---|---|---|---|---|
| SmolVLA (0.24B) | 87 | 93 | 88 | 63 | 82.75 |
| **SmolVLA (0.45B)** | 90 | 96 | 92 | 71 | 87.3 |
| SmolVLA (2.25B) | 93 | 94 | 91 | 77 | 88.75 |

These are the authors' own trained models, **not** scores for either Hub checkpoint. Other measurements run lower: the CRT paper noted in `CLAUDE.md` saw 43% on LIBERO-10, and the community run above saw 79% on Spatial. Compare M2 baselines with those in mind.

**Published collapse under corruption (used in the final pitch).** CRT paper ([arXiv 2602.01158](https://arxiv.org/abs/2602.01158)), Table II, LIBERO-10, average success rate, without CRT:

| Model | Clean | Centered square | Gaussian noise | Horiz. lines (0.5) | Horiz. lines (0.2) | Water drops |
|---|---|---|---|---|---|---|
| π0.5 | 90.0% | 65.0% | 87.0% | **2.0%** | 62.0% | 68.0% |
| SmolVLA | 43.0% | 16.0% | 13.0% | **0.0%** | 1.0% | 11.0% |

Their corruptions are occlusions and noise, not ours, and their checkpoints and suite differ from ours. Cite them only as evidence that strong clean scores can collapse under image corruption.

## Clean baselines (M2)

`HuggingFaceVLA/smolvla_libero`, `n_action_steps=10`, all 10 tasks x init states 0 and 1, base seed 1000:

| Suite | Clean success | 95% Wilson CI | Paper, 0.45B model |
|---|---|---|---|
| **`libero_object` (chosen)** | **17/20 = 85%** | 64-95% | 96 |
| `libero_spatial` | 11/20 = 55% | 34-74% | 90 |
| `libero_goal` | 11/20 = 55% | 34-74% | 92 |
| `libero_10` | 9/20 = 45% | 26-66% | 71 |

**The suite is `libero_object`**, per the rule to use the highest measured clean success. Its 85% is a reasonable margin from the paper's 96%, given the wide CI and that the paper tested its own model. `libero_10` agrees with the 43% in the CRT paper. The other three suites sit well below the paper, which has not been investigated, since the MVP doesn't use them. The community's 79% on Spatial used `n_action_steps=1` and a different harness, so 55% may reflect the setting or the small sample.

Results: `results/clean_baseline/` is `libero_object`; the others are in `results/clean_baseline_libero_<suite>/`.

**Severity-0 check passed exactly.** Rerunning 8 episodes (tasks 0, 5, 8, 2) as `fog` at severity 0 reproduced every outcome and step count, including the failures. On the same device and the same EGL renderer, with the same seed, evaluation is deterministic, so an episode's outcome changes only because of the corruption. The renderer matters: see the EGL gotcha below. CIs still apply, because 20 episodes are a small sample of possible episodes.

**Pairing:** each episode's seed is `base + 1000 * task_id + init_state`, independent of the condition. A different seed changes about 4% of pixels by more than 10 levels even with the same init state, so never compare episodes across seeds.

## First sweep results (M3)

`libero_object`, `HuggingFaceVLA/smolvla_libero`, both cameras corrupted, same 20 episodes per point. Clean is 17/20 = 85% (CI 64-95%). "Half of clean" is 42.5%.

| Corruption | Severity 1 | Severity 3 | Severity 5 | First below half of clean |
|---|---|---|---|---|
| Motion blur | 8/20 = 40% | 3/20 = 15% | 0/20 | 1 |
| Defocus blur | 15/20 = 75% | 5/20 = 25% | 0/20 | 3 |
| Low light | 18/20 = 90% | 16/20 = 80% | 0/20 | 5 |
| Fog | 16/20 = 80% | 13/20 = 65% | 6/20 = 30% | 5 |

Paired exact McNemar p-values against clean, uncorrected. With 12 tests, the Bonferroni threshold is about 0.004:

| Corruption | Severity 1 | Severity 3 | Severity 5 |
|---|---|---|---|
| Motion blur | 0.012 | 0.0005 | <0.0001 |
| Defocus blur | 0.63 | 0.0018 | <0.0001 |
| Low light | 1.0 | 1.0 | <0.0001 |
| Fog | 1.0 | 0.22 | 0.0010 |

How to read these:

- **Motion blur at severity 1 is the surprise.** It is hard to see, yet it lost 10 clean successes and gained 1. Its CI (22-61%) does not overlap clean's, but p=0.012 does not survive Bonferroni, so call it strong evidence pending more episodes. The kernel check found no bug: blur centroids shift at most 0.24 px over 1500 kernels, kernels are normalized, and severity 0 reproduces clean.
- **Possible direction effect (exploratory).** At motion blur severity 1, episodes with a near-vertical blur (60-120 degrees) succeeded 7/11 times, against 1/9 otherwise. Fisher p is about 0.03, but the cutoff was chosen after seeing the data, and angle is tied to seed. This is a hypothesis to test, not a result. Severity-1 defocus changes pixels about as much and lowers sharpness more, yet lost only 3 episodes, which fits a direction effect.
- **Low light looks like a cliff, but severities 2 and 4 were not run.** The lines between 3 and 5 are interpolation. Its position also depends on the values tuned in M1, so report it as "tolerant through severity 3", not as an absolute threshold.
- **All of this is `libero_object` and 20 episodes.** Differences between neighboring points mostly fall inside the CIs.

Results: `results/mvp_sweep/episodes.csv`, `results/summary.csv`, `results/plots/smolvla_degradation.png`.

## Detector dataset (F1)

Clean frames come from rerunning the 20 `libero_object` clean-baseline episodes, with the same checkpoint, seeds (`1000 + 1000*task + init`), init states 0 and 1, `n_action_steps=10`, and Intel EGL rendering (pinned with `MUJOCO_EGL_DEVICE_ID=2` for this run, before the `pick_egl_device` fix; see the gotcha below). **All 20 reproduced the baseline's outcome and step count exactly.** The existing videos weren't usable: there's only one clean `libero_object` video, and mp4 compression adds artifacts the detector could learn.

```bash
env -u PYTHONPATH -u LD_LIBRARY_PATH conda run -n vla python scripts/extract_clean_frames.py
env -u PYTHONPATH -u LD_LIBRARY_PATH conda run -n vla python scripts/build_detector_sets.py
```

- Every 2nd step, both cameras, lossless PNG, upright, 256x256, in `data/detector/clean/` (gitignored, 357 MB). Takes about 6 minutes, then about 2 minutes for the fixed sets.
- **Split by task**, because frames from one episode are near-duplicates. The list is in `data/detector/splits.csv`.
- **Train** corrupts on the fly: `none` with probability 0.2, otherwise a uniform kind and severity 1-5. Each sample gets its own child rng, because `motion_blur` reads its angle from a copy of the rng and a shared rng would repeat the angle.
- **Val and test** are fixed: every frame x 21 labels (`none` at 0, plus 4 kinds x severities 1-5), with seed 595 and one rng per (frame, kind, severity). Labels are in `data/detector/{val,test}/labels.csv`.
- Corruption is at 256x256; resizing to 224 belongs to the model's preprocessing.

| Split | Tasks | Clean frames (agentview + wrist) | Fixed images | Disk |
|---|---|---|---|---|
| Train | 0-6 | 2,376 (1,188 + 1,188) | on the fly | |
| Val | 7 | 268 (134 + 134) | 5,628 | 531 MB |
| Test | 8, 9 | 736 (368 + 368) | 15,456 | 1.4 GB |

`none` is 20% of training samples but 1 of 21 labels (about 5%) in val and test, so report per-kind metrics. Counts are in `data/detector/counts.json`; the sample grid is `results/detector/val_grid.png` (checked: severity increases left to right in every row, the views are upright, and the labels match the images).

## Detector training and test results (F2)

```bash
env -u PYTHONPATH -u LD_LIBRARY_PATH conda run -n vla python scripts/train_detector.py   # about 9 min
env -u PYTHONPATH -u LD_LIBRARY_PATH conda run -n vla python scripts/eval_detector.py    # test split, once
```

- **Model:** torchvision ResNet-18 with ImageNet weights (`IMAGENET1K_V1`, a 45 MB download cached in `~/.cache/torch`), with `fc` replaced by two linear heads: kind (5) and severity (6). Loss is the sum of the two cross-entropies. Adam, lr 1e-4, batch 32, seed 595, 10 epochs.
- **An epoch** is each of the 2,376 training frames 4 times (9,504 samples), each with a fresh corruption. The plan doesn't define an epoch, and a single pass is only 75 batches.
- **Input:** `preprocess()` resizes any HxWx3 uint8 RGB image to 224x224 with `INTER_AREA` (non-square images are squashed, not cropped) and applies ImageNet normalization. Training, evaluation and `predict()` all use it.
- **Decision rule (`decide()`):** the heads are independent and can disagree, so `none` forces severity 0, and a corruption takes the best severity among 1-5. Metrics use the same rule as the app.
- **Checkpoint:** `models/detector.pt` (45 MB), with the lowest validation loss, from epoch 10 (val loss 0.0128). Epochs 6 and 7 were within 0.0005. `load_detector()` maps it to CPU. On CPU it loads in about 1 s and predicts in about 20 ms, including at 1080p.

**Diagnostics.** Training loss fell from 0.54 to 0.03-0.05, so there's no optimization problem. Validation loss stayed below training loss throughout, so there's no overfitting gap. Two reasons it sits below: training samples are 20% `none` (versus 5% in val), and training metrics are averaged mid-epoch while the model is still learning. The per-epoch log is in `results/detector/history.csv`; the plot is `results/detector/curves.png`.

**Test split (tasks 8-9, 15,456 images, evaluated once):**

| | Kind acc | Severity exact | Severity ±1 |
|---|---|---|---|
| Detector | 99.95% | 99.66% | 100% |
| Chance | 20% | 16.7% | |

All 59 errors are motion blur: 50 at severity 2 predicted as 1 (kernel lengths 5 vs. 3 px), 6 at severity 1 predicted as defocus blur (the confusion the plan expected), 1 at severity 4 predicted as defocus blur, and 2 at severity 3 predicted as 4. Every other kind is 100% on both kind and severity. Agentview and wrist score within 0.1 points of each other. Full numbers are in `results/detector/metrics.json`, the confusion matrix is `results/detector/confusion_kind.png`, and per-image predictions are in `results/detector/predictions_test.csv`.

**What the test split does and doesn't show.** The test tasks are held out, but all `libero_object` tasks share one scene (floor, lighting, object set), and the corruptions come from the same functions and discrete parameters as training. So test accuracy measures recognition of our corruptions *in this scene*. The out-of-distribution check below measures a new scene.

### Out-of-distribution check: `libero_spatial` (added by team decision)

```bash
env -u PYTHONPATH -u LD_LIBRARY_PATH conda run -n vla python scripts/extract_clean_frames.py --suite libero_spatial --init-states 0 --stride 4 --baseline results/clean_baseline_libero_spatial/episodes.csv --out data/detector/ood_libero_spatial_clean
env -u PYTHONPATH -u LD_LIBRARY_PATH conda run -n vla python scripts/build_detector_sets.py --clean data/detector/ood_libero_spatial_clean --fixed-set ood_libero_spatial --grid results/detector/ood_libero_spatial_grid.png
env -u PYTHONPATH -u LD_LIBRARY_PATH conda run -n vla python scripts/eval_detector.py --split ood_libero_spatial
```

`libero_spatial` is a different scene: a light wooden table, plates, bowls and a stove, against `libero_object`'s grocery items and basket on a dark floor. The extraction reran the 10 clean tasks at init state 0 with the baseline's seeds, and all 10 matched the `libero_spatial` baseline's outcome and step count. Every 4th step from both cameras gave 878 frames (439 + 439). Times 21 labels, that's 18,438 fixed images (1.4 GB, gitignored). The grid is `results/detector/ood_libero_spatial_grid.png`. This set was evaluated once and not used for any choice.

| | Test (`libero_object`, same scene) | `libero_spatial` (new scene) | Chance |
|---|---|---|---|
| Kind acc | 99.95% | **91.5%** | 20% |
| Severity exact | 99.66% | **58.1%** | 16.7% |
| Severity ±1 | 100% | **87.5%** | |

- **Kind transfers; severity doesn't.** Kind stays at 84-99% per kind (fog 98.6%, `none` 99.4%, defocus 91.3%, low light 90.4%, motion blur 84.2%). Exact severity falls to 42-71% per kind.
- **Severity is overestimated, rarely underestimated.** Among images with the right kind, severity was too high 38.6% of the time and too low 3.2% (mean error +0.57 levels; fog +0.95). So in a new scene the app's risk readout errs toward caution. A likely cause is that the new scene's bright, low-texture table looks like more haze or blur than the training floor does.
- **Mild corruptions are hardest.** Kind accuracy is 70% at severity 1 and 91-100% at 2-5. 529 of 17,560 corrupted images (3.0%) were called `none`, mostly low light 1 (311) and motion blur 1 (152). The missed cases are the mildest ones.
- **The wrist camera is weaker** (kind 84.5%, ±1 80.2%) than agentview (98.6%, 94.7%). Many wrist frames are close-ups of a nearly featureless table, where blur and haze change little.
- Full numbers are in `results/detector/metrics_ood_libero_spatial.json` and the confusion matrix is `results/detector/confusion_kind_ood_libero_spatial.png`. The most common kind error is blur predicted as fog (motion blur 410, defocus 364).

**For the app and the report:** quote the test numbers as in-scene accuracy and the `libero_spatial` numbers as the expected accuracy on an unfamiliar scene. Random noise at 1080p still comes back confidently as `low_light` 5, so on images unlike LIBERO, such as real robot cameras, the prediction is only a rough guide.

## Observations

Measured from `scripts/smoke_test.py` on `libero_spatial` task 0.

- Raw env keys: `pixels`, `robot_state`.
- Cameras: `agentview_image` and `robot0_eye_in_hand_image`, shown to the policy as `observation.images.image` and `observation.images.image2` (or `camera1`, `camera2`, set through `camera_name_mapping`).
- Raw frames: `(1, 256, 256, 3)` uint8. Policy input: `(1, 3, 256, 256)` float32.
- `observation.state`: `(1, 8)`, end-effector position, axis-angle, gripper.
- Action: 7-dim in [-1, 1].
- The policy resizes images to 512x512 internally.
- Max steps: spatial 280, object 280, goal 300, `libero_10` 520, `libero_90` 400.

## Gotchas

- **The eval loop grows about 0.12 GB per episode** with the policy loaded. The first M3 sweep reached 7.1 GB at episode 36 and was OOM-killed along with VS Code. The simulator alone does not leak; the exact source was not traced. `run_sweep.py` therefore restarts a worker process every 20 episodes, which is safe because results are saved per episode and each episode seeds itself (verified: step counts match across restarts).
- **Run long sweeps outside VS Code's process group** so neither can kill the other. Use the command under "Running a long sweep".
- **EGL tracebacks at process exit are harmless.** All baseline runs exited 0 with complete CSVs.
- **robosuite only tries EGL device 0, which fails here.** The devices are 0 NVIDIA (fails with `EGL_NOT_INITIALIZED`), 1 Intel UHD (works), 2 llvmpipe (works, software). `smoke_test.py` picks the first that initializes, which is Intel, so simulator rendering uses no NVIDIA VRAM. **M2's `evaluate.py` needs the same logic.** Why NVIDIA EGL fails is not diagnosed, since it isn't needed. Pixels could differ slightly on another renderer such as Colab's, so don't compare individual episodes across machines.
- **The EGL device list changes between boots, and the renderer changes trajectories (found 2026-11-28).** After a reboot, the list was 0 NVIDIA (now *works*), 1 fails, 2 Intel UHD, 3 llvmpipe. `pick_egl_device` then picked NVIDIA. Rendering the clean baseline on NVIDIA changed step counts in 8 of the first 11 episodes and turned 2 successes (task 3, init 0 and 1) into failures. Task 0, init 1 took 139 steps on Intel (the baseline's count), 182 on NVIDIA and 144 on llvmpipe. **Every result in `results/` was rendered on Intel.** `pick_egl_device` now identifies devices by their EGL extensions, not their index: it skips NVIDIA (`EGL_NV_device_cuda`) and llvmpipe (`EGL_MESA_device_software`), and falls back to any working device only if no other hardware device works, printing a warning. With that fix, task 0, init 1 again takes 139 steps with no override. Before trusting a new machine or boot, rerun that episode as a check. `MUJOCO_EGL_DEVICE_ID` still overrides the choice. The NVIDIA-vs-Intel gap is small pixel differences compounding through closed-loop control, so it also shows how sensitive the policy is to tiny input changes.
- **`torchcodec` fails to import** because this machine has no FFmpeg shared libraries. Nothing in M0 needs it. **M5 reads `lerobot/libero` video, so it will hit this locally.** Try `--dataset.video_backend=pyav` first (`av` is installed); this is untested.
- **Set the image size explicitly.** LeRobot's `LiberoEnv` config defaults to 360x360, but both checkpoints declare 256x256, and so does the `lerobot/libero` dataset. `smoke_test.py` passes 256.
- **Raw frames are upside down.** `LiberoProcessorStep` rotates them 180 degrees before the policy sees them. M2 should corrupt the raw frame at the point where `corrupt()` is applied, and saved videos need the same rotation.
- **Flip each view separately** when building a side-by-side video. Flipping the joined image also swaps the panels.
- **LIBERO prompts on first import** if `~/.libero/config.yaml` is missing, which hangs or crashes a non-interactive run. `smoke_test.py` creates it first. Colab will hit this too.
- **Assets download on first use:** about 400 MB to `~/.cache/libero`. The Hub cache is about 3.9 GB with both checkpoints.
- **`opencv-python` and `opencv-python-headless` are both installed**, at different versions, through LeRobot's dependencies. Nothing has broken so far; check this first if `cv2` misbehaves in M1.

## Corruptions (M1)

Kernel sizes are in pixels for the 256x256 frames. No scaling was needed: on the grid, the plan's blur and fog values meet its rule that severity 1 is barely noticeable and severity 5 is hard but not blank.

**`low_light` differs from the plan**, because the plan's values failed that rule. Severity 1 halved mean brightness (119 to 57), and severity 5 was nearly blank (mean 7, contrast about 5, noise sigma 10 stronger than the remaining signal). The fixed gamma 1.2 made both ends worse.

| Severity | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Plan: brightness / noise sigma (gamma 1.2) | 0.60 / 2 | 0.40 / 4 | 0.25 / 6 | 0.15 / 8 | 0.08 / 10 |
| **Used:** brightness | 0.85 | 0.65 | 0.45 | 0.30 | 0.20 |
| **Used:** gamma | 1.04 | 1.08 | 1.12 | 1.16 | 1.20 |
| **Used:** noise sigma | 1 | 2 | 3 | 4 | 6 |

For M2, `corrupt()` is called on every step, and it costs under 8 ms per frame at severity 5, so it adds little to the 0.44 s/step:

- **Make one new `rng` per episode, seeded from the episode's seed.** `motion_blur` draws its angle from a copy of `rng` without advancing it, so the angle stays fixed for as long as the same `rng` is reused. This meets the plan's "one angle per episode" without changing the contract.
- **Both views share a blur angle** if they share an `rng`. Low-light noise still differs between views and frames, because it does advance `rng`.

Sample frames in `app/assets/` are lossless PNGs from the `libero_spatial` task 0 reset (seed 1000), rotated as the policy sees them. Generate the grid with `python scripts/frame_grid.py`; pass `--input app/assets/sample_wrist.png --output <path>` for the wrist view.

## Timing and VRAM

`HuggingFaceVLA/smolvla_libero` at `n_action_steps=1`, batch size 1, no half precision:

| | s/step | Worst case, 280 steps | Peak VRAM |
|---|---|---|---|
| GPU | 0.44 | about 2 min | 1.24 GB reserved by torch, about 1.4 GB in `nvidia-smi` |
| CPU | 4.35 | about 20 min | n/a |

**It fits in 4 GB without half precision**, so `--amp` is not needed and M0-M2 can stay local.

At `n_action_steps=10`, a 20-episode `libero_object` baseline took about 5 minutes (15 s per episode). A failed episode takes about 30 s, so the 240-episode M3 sweep takes at most about 2 hours.

## Running a long sweep

```bash
R=$PWD
systemd-run --user --unit=vla-sweep --collect -p MemoryMax=8G -p MemorySwapMax=2G \
  -p WorkingDirectory="$R" \
  -p StandardOutput=append:"$R/results/mvp_sweep/sweep.log" -p StandardError=append:"$R/results/mvp_sweep/sweep.log" \
  /usr/bin/env -u PYTHONPATH -u LD_LIBRARY_PATH ~/anaconda3/envs/vla/bin/python scripts/run_sweep.py configs/mvp_sweep.yaml
```

Check it with `systemctl --user is-active vla-sweep` and `tail results/mvp_sweep/sweep.log`. Stop it with `systemctl --user stop vla-sweep`. Rerunning the same command resumes from the CSV.

## Smoke test results

`libero_spatial` task 0, seed 1000, init state 0. One episode says nothing about the success rate; these show that the pipeline and success detection work.

| Run | Result | Time | Video |
|---|---|---|---|
| GPU | Success at step 74 | 32 s | `results/smoke_test/smoke_test.mp4` |
| CPU | Success at step 73 | 318 s | `results/smoke_test/smoke_test_cpu.mp4` |

Both videos are gitignored. The CPU video predates the panel fix, so its panels are swapped: wrist is on the left. **The same seed gave different step counts on CPU and GPU**, so don't expect exact reproduction across devices. The M2 severity-0 check should compare runs on the same device.
