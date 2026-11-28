"""Streamlit app: explore corruptions, see SmolVLA's results, watch rollouts, and check an image (F3).

Shows precomputed results and runs only the degradation detector, on CPU. The simulator and
SmolVLA never run here. Run locally with: streamlit run app/streamlit_app.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Community Cloud runs from the repo root, but `src` must be importable however the app starts.
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from src.corruptions import KINDS, MAX_SEVERITY, corrupt  # noqa: E402
from src.detector import load_detector, predict  # noqa: E402
from src.risk import lookup_risk  # noqa: E402

ASSETS = ROOT / "app" / "assets"
RESULTS = ROOT / "results"
REPO_URL = "https://github.com/jutrasd/CPE-595-Project---VLA-Robustness-Under-Environmental-Noise"

LABELS = {
    "none": "None (clean)",
    "motion_blur": "Motion blur",
    "defocus_blur": "Defocus blur",
    "low_light": "Low light",
    "fog": "Fog",
}
SAMPLES = {
    "LIBERO-Object, overhead camera (training scene)": "sample_object_agentview.png",
    "LIBERO-Object, wrist camera (training scene)": "sample_object_wrist.png",
    "LIBERO-Spatial, overhead camera (unfamiliar scene)": "sample_agentview.png",
    "LIBERO-Spatial, wrist camera (unfamiliar scene)": "sample_wrist.png",
}
RISK_BOX = {"Low": st.success, "Medium": st.warning, "High": st.error}
RISK_CAPTION = (
    "Estimated from simulation results for SmolVLA on LIBERO; relative risk, not a guarantee "
    "for your robot."
)


@st.cache_data
def load_sample(name: str) -> np.ndarray:
    """Return a sample frame as HxWx3 uint8 RGB."""
    return np.array(Image.open(ASSETS / name).convert("RGB"))


@st.cache_data
def corrupted(name: str, kind: str, severity: int, seed: int) -> np.ndarray:
    """Return a sample frame corrupted with a fixed seed, so the slider is repeatable."""
    return corrupt(load_sample(name), kind, severity, np.random.default_rng(seed))


@st.cache_data
def load_summary() -> pd.DataFrame:
    """Return SmolVLA's success rates with 95% Wilson CIs per setting."""
    return pd.read_csv(RESULTS / "summary.csv")


@st.cache_data
def load_metrics() -> tuple[dict, dict]:
    """Return the detector's test and out-of-distribution metrics."""
    test = json.loads((RESULTS / "detector" / "metrics.json").read_text())
    ood = json.loads((RESULTS / "detector" / "metrics_ood_libero_spatial.json").read_text())
    return test, ood


@st.cache_resource
def load_model():
    """Load the detector once per server process, on CPU."""
    return load_detector(str(ROOT / "models" / "detector.pt"))


def pct(x: float) -> str:
    """Format a rate as a whole-number percentage."""
    return f"{x:.0%}"


def acc(x: float) -> str:
    """Format a detector accuracy. Two decimals near 100%, so 99.95% doesn't display as 100.0%."""
    return f"{x:.2%}" if x >= 0.995 else f"{x:.1%}"


def explore_tab() -> None:
    """Pick a frame and a corruption, and drag the severity slider."""
    st.subheader("What the robot's camera sees")
    st.write(
        "Each corruption has severities 1 (barely visible) to 5 (hard to see through). "
        "These are the exact images SmolVLA received during our simulation runs."
    )
    controls, before, after = st.columns([1, 1, 1])
    with controls:
        sample = st.selectbox("Camera frame", list(SAMPLES), key="explore_sample")
        kind = st.selectbox("Corruption", KINDS[1:], format_func=LABELS.get, key="explore_kind")
        severity = st.slider("Severity", 0, MAX_SEVERITY, 3, key="explore_severity")
        seed = 0
        if kind in ("motion_blur", "low_light"):
            seed = st.number_input(
                "Random seed (blur direction, sensor noise)", 0, 999, 0, key="explore_seed"
            )
    name = SAMPLES[sample]
    before.image(load_sample(name), caption="Original", width=340)
    after.image(corrupted(name, kind, severity, seed), caption=f"{LABELS[kind]}, severity {severity}",
                width=340)

    if severity > 0:
        risk = lookup_risk(kind, severity, load_summary())
        text = (f"SmolVLA's measured task success with this corruption on both cameras: "
                f"**{pct(risk['success_rate'])}** (95% CI {pct(risk['ci_low'])}–{pct(risk['ci_high'])}, "
                f"{risk['n']} episodes), vs. 85% clean.")
        st.info(text + (f" {risk['note']}" if risk["note"] else ""))


def results_tab() -> None:
    """Show the degradation plot, the success table with CIs, and the key findings."""
    st.subheader("How SmolVLA fails as images degrade")
    st.write(
        "SmolVLA (450M parameters, pretrained LIBERO checkpoint) ran 20 episodes per setting on "
        "LIBERO-Object: 10 tasks × 2 starting states, with the same seeds in every setting, so each "
        "corrupted episode has a clean twin. Error bars are 95% Wilson confidence intervals."
    )
    st.image(str(RESULTS / "plots" / "smolvla_degradation.png"), width="stretch")

    st.markdown("**Key findings**")
    st.markdown(
        "- At severity 5, every corruption is below clean: 0% success for motion blur, defocus "
        "blur and low light, and 30% for fog (clean: 85%).\n"
        "- Motion blur is the only corruption that is already below clean at severity 1: 40% "
        "[22–61%] vs. 85% [64–95%], with non-overlapping confidence intervals, even though the "
        "blur is hard to see.\n"
        "- Low light is not distinguishable from clean through severity 3 (80% [58–92%]), then "
        "collapses to 0% at severity 5.\n"
        "- Motion blur suggests the steepest decline: it falls below half of clean at severity 1, "
        "against 3 for defocus blur and 5 for low light and fog. Its confidence intervals overlap "
        "defocus blur's, so this is suggestive, not established."
    )

    # Clean first, then the corruptions in their usual order.
    summary = load_summary().sort_values(
        ["corruption", "severity"], key=lambda c: c.map(KINDS.index) if c.name == "corruption" else c
    )
    table = pd.DataFrame({
        "Corruption": summary["corruption"].map(LABELS),
        "Severity": summary["severity"],
        "Successes": summary["successes"].astype(str) + " / " + summary["n"].astype(str),
        "Success rate": summary["success_rate"].map(pct),
        "95% CI": [f"{pct(lo)}–{pct(hi)}" for lo, hi in zip(summary["ci_low"], summary["ci_high"])],
        "Risk level": [lookup_risk(k, int(s), summary)["level"]
                       for k, s in zip(summary["corruption"], summary["severity"])],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("Risk level: success ≥ 70% Low, 40–70% Medium, below 40% High. "
               "Severities 2 and 4 were not run.")


def rollouts_tab() -> None:
    """Show clean vs. corrupted rollouts of the same episode."""
    st.subheader("Same episode, same seed: clean vs. corrupted")
    st.write(
        "Task: *pick up the ketchup and place it in the basket* (LIBERO-Object task 4). Each video "
        "shows the overhead camera on the left and the wrist camera on the right, exactly as the "
        "policy saw them. The only difference between the two runs is the corruption."
    )
    clean, blurred = st.columns(2)
    with clean:
        st.video(str(ASSETS / "rollout_clean_object_task4_init0.mp4"))
        st.success("Clean: succeeds in 145 steps.")
    with blurred:
        st.video(str(ASSETS / "rollout_motion_blur_s1_object_task4_init0.mp4"))
        st.error("Motion blur, severity 1: fails, timing out at 280 steps.")
    st.caption("Motion blur at severity 1 is barely visible, yet it changes the outcome.")


def check_tab() -> None:
    """Run the detector on an uploaded or sample image and show the risk readout."""
    st.subheader("Check an image")
    st.write(
        "Our degradation detector (a ResNet-18 we trained) estimates which corruption an image "
        "has and how severe it is, then looks up how SmolVLA performed at that level."
    )
    source = st.radio("Image", ["Use a sample frame", "Upload your own"], horizontal=True,
                      key="check_source")
    truth = None
    if source == "Use a sample frame":
        left, right = st.columns(2)
        sample = left.selectbox("Camera frame", list(SAMPLES), key="check_sample")
        kind = right.selectbox("Corrupt it first with", KINDS, format_func=LABELS.get,
                               index=KINDS.index("fog"), key="check_kind")
        severity = 0 if kind == "none" else right.slider("Severity", 1, MAX_SEVERITY, 3,
                                                         key="check_severity")
        image = corrupted(SAMPLES[sample], kind, severity, 0)
        truth = (kind, severity)
    else:
        upload = st.file_uploader("Camera image", type=["png", "jpg", "jpeg", "webp", "bmp"],
                                  key="check_upload")
        if upload is None:
            st.caption("Upload a frame from a robot camera to check it.")
            return
        try:
            image = np.array(Image.open(upload).convert("RGB"))
        except Exception:  # noqa: BLE001 - any unreadable file gets the same message
            st.error("Couldn't read that file as an image.")
            return

    with st.spinner("Running the detector..."):
        result = predict(load_model(), image)
    risk = lookup_risk(result["kind"], result["severity"], load_summary())

    shown, readout = st.columns([1, 1.3])
    shown.image(image, width=340)
    with readout:
        detected = LABELS[result["kind"]] + ("" if result["kind"] == "none"
                                             else f", severity {result['severity']}")
        st.markdown(f"### Detected: {detected}")
        if truth is not None:
            applied = LABELS[truth[0]] + ("" if truth[0] == "none" else f", severity {truth[1]}")
            st.caption(f"Actually applied: {applied}")
        rate = (f"SmolVLA's measured success: {pct(risk['success_rate'])} "
                f"(95% CI {pct(risk['ci_low'])}–{pct(risk['ci_high'])}, {risk['n']} episodes).")
        RISK_BOX[risk["level"]](f"**Risk: {risk['level']}.** {rate}")
        if risk["note"]:
            st.caption(risk["note"])
        st.caption(RISK_CAPTION)

    kinds, severities = st.columns(2)
    with kinds:
        st.markdown("**Corruption type**")
        for kind, p in sorted(result["kind_probs"].items(), key=lambda kv: -kv[1]):
            st.progress(p, text=f"{LABELS[kind]}: {p:.1%}")
    with severities:
        st.markdown("**Severity**")
        for level, p in enumerate(result["severity_probs"]):
            st.progress(p, text=f"Severity {level}: {p:.1%}")

    test, ood = load_metrics()
    st.caption(
        f"How far to trust this: on held-out tasks in the training scene, the detector got the type "
        f"right {acc(test['overall']['kind_acc'])} of the time and the exact severity "
        f"{acc(test['overall']['severity_acc'])}. In an unfamiliar LIBERO scene those fall to "
        f"{acc(ood['overall']['kind_acc'])} and {acc(ood['overall']['severity_acc'])}, and severity "
        f"tends to read about one level high. On images unlike LIBERO, such as a real robot's "
        f"camera, treat the result as a rough guide."
    )


def about_tab() -> None:
    """Problem, method, pipeline, detector metrics, limitations, team and repo link."""
    st.subheader("About this project")
    st.markdown(
        "**Problem.** Robot manipulation policies see the world through cameras, and real cameras "
        "blur, lose light and fog up. Vision-language-action models (VLAs) are known to be "
        "brittle, but how they fail as images degrade step by step is less clear. We measure "
        "that, and we built a detector that tells an engineer when a camera feed is in the "
        "danger zone.\n\n"
        "**Method.** We ran SmolVLA in the LIBERO simulator and corrupted both camera images "
        "before the policy saw them: motion blur, defocus blur, low light and fog, each at "
        "graded severities. Every setting used the same seeds and starting states, so outcomes "
        "are paired with a clean twin. Separately, we trained a ResNet-18 (ImageNet weights) to "
        "predict the corruption type and severity from one image, using clean simulator frames "
        "that our corruption code labels automatically."
    )
    st.markdown("**Pipeline**")
    st.graphviz_chart(
        """
        digraph {
          rankdir=LR; node [shape=box, style="rounded", fontsize=11];
          subgraph cluster_offline { label="Offline (laptop GPU)"; style=dashed;
            sim [label="LIBERO simulator\\n(MuJoCo)"];
            corrupt [label="corrupt()\\nblur, low light, fog\\nseverity 0-5"];
            vla [label="SmolVLA\\npolicy"];
            sweep [label="Success per episode\\n→ summary.csv\\n(Wilson CIs)"];
            frames [label="Clean frames\\n(held-out tasks)"];
            train [label="Train ResNet-18\\ndetector"];
            weights [label="models/detector.pt"];
            sim -> corrupt [label=" camera images", fontsize=9];
            corrupt -> vla;
            vla -> sim [label=" actions", fontsize=9];
            vla -> sweep;
            sim -> frames -> train -> weights;
            corrupt -> train [style=dotted, label=" labels", fontsize=9];
          }
          subgraph cluster_online { label="Online (this app, CPU)"; style=dashed;
            app [label="Streamlit app\\nslider · results · rollouts"];
            check [label="Check an image:\\ndetector + risk lookup"];
          }
          sweep -> app; sweep -> check; weights -> check;
        }
        """
    )

    test, ood = load_metrics()
    st.markdown("**Detector accuracy**")
    rows = []
    for name, m in [("Held-out tasks, training scene (LIBERO-Object)", test),
                    ("Unfamiliar scene (LIBERO-Spatial)", ood)]:
        o = m["overall"]
        rows.append({"Test set": name, "Images": f"{o['n']:,}", "Type": acc(o['kind_acc']),
                     "Severity (exact)": acc(o['severity_acc']),
                     "Severity (within 1)": acc(o['severity_within1'])})
    rows.append({"Test set": "Chance", "Images": "", "Type": "20.0%", "Severity (exact)": "16.7%",
                 "Severity (within 1)": ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.markdown(
        "**Limitations.**\n"
        "- Simulation only: no physical robot, and the corruptions are synthetic.\n"
        "- One policy (SmolVLA) on one LIBERO suite, with 20 episodes per setting, so many "
        "differences are within the confidence intervals.\n"
        "- The detector is reliable in the scene it trained on, weaker in a new scene, and "
        "untested on real camera images.\n\n"
        "**Future work.** A vision-only baseline policy (ACT), corruption-augmented training, "
        "corrupting one camera at a time, and driving simulators.\n\n"
        "**Team.** Danny, William and Jagger, CPE 595 Applied Machine Learning "
        "(Dr. Tao Han), Stevens Institute of Technology.\n\n"
        f"**Code and data:** [{REPO_URL.split('/')[-1]}]({REPO_URL})"
    )


def main() -> None:
    """Lay out the page and its five tabs."""
    st.set_page_config(page_title="VLA Robustness Under Visual Degradation", layout="wide")
    st.title("VLA Robustness Under Visual Degradation")
    st.caption("How a robot policy fails as its camera images degrade, and a detector that flags it.")
    tabs = st.tabs(["Explore corruptions", "Results", "Rollouts", "Check an image", "About"])
    with tabs[0]:
        explore_tab()
    with tabs[1]:
        results_tab()
    with tabs[2]:
        rollouts_tab()
    with tabs[3]:
        check_tab()
    with tabs[4]:
        about_tab()


main()
