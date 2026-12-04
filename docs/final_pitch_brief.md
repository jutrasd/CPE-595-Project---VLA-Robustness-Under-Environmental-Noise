# Final Pitch Brief: instructions for Claude in PowerPoint

**Task:** build our final 10-minute pitch by editing our midterm deck, **CPE595_Midterm_Report_Presentation_Group_2** (13 slides).

- Change only what this brief says to change. Keep the deck's design: fonts, colors, title style and layout.
- The final deck has **11 slides**. For each one, the brief says whether to REUSE a midterm slide, TRIM one, or build a NEW one.
- **Delete midterm slides 2, 4, 5, 6 and 11.** Midterm slide 7's image moves to the demo slide; slides 8 and 9 merge into one.
- **Text limits on every slide:** at most 3 bullets, at most about 12 words per bullet, and one visual. Put all detail in the speaker notes.
- **Titles are full sentences** that state the slide's point.
- **Numbers:** use only the numbers written here. Don't round them, and don't add any.
- **Images:** you can't read our repo, so leave a clearly labeled placeholder wherever a slide needs an image file. We'll insert the images by hand from the checklist at the end.

Team: Danny Jutras, William He, Jagger Langhorn. CPE 595 Applied Machine Learning, Dr. Tao Han, Stevens. Live app: https://robosight.streamlit.app/. Repo: https://github.com/jutrasd/CPE-595-Project---VLA-Robustness-Under-Environmental-Noise

## Criteria coverage

| Grading criterion | Slides |
|---|---|
| Problem definition | 2, 3 |
| Motivation | 2 |
| Why AI | 3, 6 |
| AI tools used | 9 |
| Innovation | 8, plus the restoration line on 3 |
| Technical depth | 4, 5, 6 |
| UX | 7 (the demo flow itself) |
| Societal impact | 8, plus the robot settings on 2 |

## Timing

The total is 9:45: 7:15 of slides plus the 2:30 demo, with 15 seconds of slack for handoffs. Each presenter speaks for 3:15.

| # | Slide | Presenter | Time | Running total |
|---|---|---|---|---|
| 1 | Title | Danny | 0:15 | 0:15 |
| 2 | Problem and motivation | Danny | 0:45 | 1:00 |
| 3 | Why AI: our approach | Danny | 0:45 | 1:45 |
| 4 | Pipeline | Danny | 0:45 | 2:30 |
| 5 | Results | William | 1:15 | 3:45 |
| 6 | Degradation detector | William | 1:05 | 4:50 |
| 7 | Live demo | Jagger | 2:30 | 7:20 |
| 8 | Innovation and societal impact | Jagger | 0:45 | 8:05 |
| 9 | AI tools | Danny | 0:45 | 8:50 |
| 10 | Limitations and future work | William | 0:40 | 9:30 |
| 11 | Thank you | William | 0:15 | 9:45 |

Presenter totals: Danny 3:15 (slides 1–4, 9), William 3:15 (slides 5, 6, 10, 11), Jagger 3:15 (slides 7, 8).

---

## Slide 1: How Robot Policies Fail as Camera Images Degrade

- **Presenter / time:** Danny, 0:15
- **Source:** REUSE (midterm slide 1)
- **Changes:**
  - Keep the title, the team line, the course line and the robot image.
  - Replace the blue subtitle "Classify Visual Degradation" with: **"Measuring what breaks a robot policy, and a detector that flags it"**. (TODO: team to confirm this final subtitle.)
  - Replace "Midterm progress presentation, November 8, 2026" with **"Final presentation, TODO: presentation date"**.
  - Delete the "Video Recording:" line and the Zoom link.
- **Bullets:** none (title slide).
- **Visual:** keep the existing robot image.
- **Speaker notes:** "We're Group 2. We studied how a robot's control policy fails as its camera images get worse, and we built a tool that flags a degraded camera before it causes a failure."

## Slide 2: Real Robot Cameras Degrade, and Policies That Ace Clean Benchmarks Collapse

- **Presenter / time:** Danny, 0:45
- **Source:** NEW
- **Bullets:**
  - Homes, warehouses and assistive care won't have perfect cameras
  - π0.5 on LIBERO-10: 90% clean, 2% with occluded images¹
  - We ask: which degradations break a VLA, and how fast?
- **Footnote:** ¹ CRT, arXiv 2602.01158, Table II (horizontal-line occlusion, 0.5).
- **Visual:** `results/pitch/clean_vs_motion_blur_s5.png`, the same LIBERO-Object frame clean and with severity-5 motion blur. Place it large, on the right half.
- **Speaker notes:** "Robots are moving into homes, warehouses and assistive care, where cameras get motion blur, go out of focus, sit in dim light or fog up. Vision-language-action models, or VLAs, score well on clean benchmarks, but published work shows them collapsing under image corruption: π0.5 drops from 90% to 2% on LIBERO-10, and SmolVLA from 43% to 0%, when the images are partly occluded. Those were occlusions; we wanted to know how a VLA fails under everyday camera degradation, step by step. On the right is one of our test frames, clean and at our worst motion blur."

## Slide 3: We Measure What Breaks a VLA, Then Train a Model to Recognize It

- **Presenter / time:** Danny, 0:45
- **Source:** NEW. It folds in midterm slide 2 as one line.
- **Bullets:**
  - Measure: graded corruptions on SmolVLA, paired episodes, confidence intervals
  - Recognize: a CNN predicts corruption type and severity from one image
  - Restoration was already published, costly, and hurt clean performance, so we diagnose instead
- **Visual:** draw three boxes left to right, with arrows: **"1. Measure"** (simulator icon, "SmolVLA under 4 corruptions × 5 severities") → **"2. Recognize"** (camera icon, "CNN: type + severity") → **"Risk level"** (traffic-light badge: Low / Medium / High). Use the deck's dark-blue accent for the arrows.
- **Speaker notes:** "Our approach has two parts. First, we measure which degradations break the policy, and at what severity, using paired episodes so each corrupted run has a clean twin. Second, we train a CNN to recognize the degradation from a single image. Hand-written rules can't do this reliably, because the corruptions overlap visually: low light and fog both cut contrast, and light motion blur looks like defocus. We considered restoring images instead, but the CRT paper already did that on LIBERO: training took over 32 hours on a Quadro 6000, and it lowered SmolVLA's clean success from 43.0% to 33.0%."

## Slide 4: Only the Policy's View Is Corrupted, and the Results Feed a Live Tool

- **Presenter / time:** Danny, 0:45
- **Source:** TRIM (midterm slide 3)
- **Changes:**
  - Keep the flow diagram: LIBERO sim → camera frames → corrupt(frame, kind, severity, rng) → SmolVLA → 7-dim action, with the feedback arrow, plus success/fail → one CSV row per episode.
  - **Delete the "Policy interface" text box.**
  - **Add one arrow** from "one CSV row per episode" to a new box, **"Degradation detector → Streamlit app"**, styled like the "corrupt(...)" box (dark-blue fill), so the diagram shows the whole system.
  - Keep the "What changes" heading with its 2 bullets.
- **Bullets (existing, keep):**
  - Corruption hits every step, before the policy sees the frame
  - Simulator state is untouched, so only perception changes
- **Visual:** the trimmed diagram.
- **Speaker notes:** "We run SmolVLA in the LIBERO simulator and corrupt both camera images on every step, before the policy sees them. The simulator itself is untouched, so any change in outcome comes from perception alone. Every episode writes one row of results. The same corruption code labels clean frames for our detector, and the results and detector together power the app you'll see in the demo."

## Slide 5: Every Corruption Breaks SmolVLA by Severity 5, and Motion Blur Breaks It at Severity 1

- **Presenter / time:** William, 1:15
- **Source:** TRIM (midterm slides 8 and 9, merged)
- **Changes:**
  - Keep slide 8's plot.
  - Delete both grey text boxes from slide 8.
  - From slide 9, keep only the top 3 findings, as the 3 bullets below. Drop slide 9's table and its SUGGESTS and CONTEXT lines.
- **Bullets:**
  - Severity 5: 0% for both blurs and low light; 30% for fog
  - Motion blur alone drops below clean at severity 1: 40% vs. 85%
  - Low light: no detectable drop through severity 3, then 0%
- **Visual:** `results/plots/smolvla_degradation.png` (already on midterm slide 8). Make it as wide as the slide allows, with the 3 bullets underneath.
- **Speaker notes:** "Each point is 20 paired episodes, and the bands are 95% Wilson confidence intervals; we only call a difference real when the intervals don't overlap. Clean success is 85% [64.0, 94.8], and rerunning episodes at severity 0 reproduced it exactly, so any drop comes from the corruption. Motion blur is the surprise: at severity 1 it is barely visible, yet success falls to 40% [21.9, 61.3]. Low light is the opposite: 80% [58.4, 91.9] at severity 3, statistically indistinguishable from clean, then 0% at severity 5."

## Slide 6: A ResNet-18 Recognizes Corruption Type and Severity from a Single Image

- **Presenter / time:** William, 1:05
- **Source:** NEW
- **Bullets:**
  - Held-out tasks: 99.95% type, 99.66% severity (chance: 20%, 16.7%)
  - Unfamiliar scene: 91.5% type, 58.1% severity, 87.5% within one level
  - Labels come free from corrupt(); split by task to prevent leakage
- **Visual:** `results/detector/confusion_kind.png` (type confusion matrix, test split).
- **Speaker notes:**
  - "The detector is an ImageNet-pretrained ResNet-18 with two heads, one for type and one for severity; it trained in about 9 minutes on our laptop. Labels are free, because our corruption code knows what it applied. We split by task, not by frame, since frames from one episode are near-duplicates. Training loss fell from 0.54 to about 0.03 to 0.05, and validation loss stayed below it, so there was no optimization problem and no overfitting."
  - "On 15,456 held-out test images, only 59 were wrong, all motion blur: mostly severity 2 read as 1, and 6 light motion blurs read as defocus, the confusion we expected. In a scene it never saw, type accuracy holds at 91.5%, but severity tends to read high, which makes the app's risk warning cautious rather than optimistic."

## Slide 7: Live Demo: From a Degraded Frame to a Risk Level in Seconds

- **Presenter / time:** Jagger, 2:30
- **Source:** NEW. Midterm slide 7's frame grid image moves here.
- **Bullets:**
  - robosight.streamlit.app
- **Visual:** `results/frame_grid.png` (midterm slide 7's image: every corruption at severities 0–5), under the URL. Also embed the backup demo video on this slide, hidden or on click. (TODO: record the 2:30 backup video.)
- **Speaker notes:** "Let's see it live." Demo script, 2:30 total:
  1. **Explore corruptions, 0:30.** Pick the LIBERO-Object overhead frame, choose motion blur, and drag severity from 0 to 5. Point out the measured SmolVLA success under the image. *(UX: immediate visual feedback.)*
  2. **Results, 0:30.** Show the plot and table with confidence intervals. *(Technical depth.)*
  3. **Rollouts, 0:45.** Play clean and motion blur severity 1 side by side: same episode and seed, success vs. failure. *(Problem definition, made visible.)*
  4. **Check an image, 0:45.** Pick a sample frame, corrupt it with fog at severity 3, and read out the predicted type, severity and risk level, plus the caption that it is relative risk, not a guarantee. *(Why AI, and societal impact: a usable safety check.)*

## Slide 8: Our Contribution Is Diagnosis: Paired Severities and a Detector Tied to Measured Risk

- **Presenter / time:** Jagger, 0:45
- **Source:** NEW
- **Bullets:**
  - New: graded, paired severities on a VLA, with confidence intervals
  - New: one image → detected degradation → measured policy risk
  - Helps engineers vet camera setups; runtime safety check is future work
- **Visual:** two columns. Left, **"What's new"**, with a small severity ladder (1 → 5). Right, **"Who benefits"**, with icons for a robotics engineer, a warehouse and a home-assist robot.
- **Speaker notes:** "Benchmarks like LIBERO-Plus and VLA-Arena already show VLAs are brittle; our contribution is diagnosis. We measure graded, paired severities, so you can see where each corruption starts to hurt, and we connect a single camera image to that measured risk. We deliberately avoided image restoration, which was costly and hurt clean performance in prior work. The people who benefit are engineers checking a robot's camera setup before deployment, and, as future work, a runtime check that warns when a camera feed degrades, which matters most for robots working around people."

## Slide 9: Claude Code Sped Us Up, but We Verified Rather Than Trusted Its Output

- **Presenter / time:** Danny, 0:45
- **Source:** TRIM (midterm slide 10)
- **Changes:**
  - Delete the table.
  - Keep only the 2 stories below as bullets, plus the takeaway as the third bullet.
- **Bullets:**
  - Memory leak: sweep grew 0.12 GB per episode, crashed at 36
  - Overstated results: called rankings firm that the confidence intervals didn't support
  - Takeaway: AI tools speed us up; we verify, not trust
- **Visual:** two side-by-side story cards with icons (a memory chip; a chart with a question mark), each labeled **"Caught by: …"**: "out-of-memory crash" and "rechecking against the confidence intervals".
- **Speaker notes:** "We used Claude Code, Anthropic's coding agent, for setup, most of the code, running experiments and drafting documents, and Claude in PowerPoint helped build this deck. Two stories show why we verify. Its sweep loop leaked about 0.12 GB per episode, and the out-of-memory killer stopped the run at episode 36; we fixed it by restarting the worker every 20 episodes. It also described results more firmly than the confidence intervals allowed, so every claim in this talk was rechecked against the raw data."

## Slide 10: Our Results Are Simulation-Only with Wide Intervals; Next Comes Broader Testing

- **Presenter / time:** William, 0:40
- **Source:** TRIM (midterm slide 12), merged with future work.
- **Changes:**
  - Make this a two-column slide in midterm slide 12's style (blue bar beside each item).
  - Left column "Limitations", right column "Future work", 3 items each.
- **Limitations:**
  - Simulation only; synthetic corruptions
  - One policy, one suite, 20 episodes per setting
  - Detector weaker in new scenes; untested on real cameras
- **Future work:**
  - Vision-only baseline policy (ACT)
  - Training with corruption augmentation
  - Per-camera corruption and a runtime safety monitor
- **Visual:** the two-column layout itself.
- **Speaker notes:** "Everything here is simulation, with synthetic corruptions and no physical robot. With 20 episodes per setting, the confidence intervals are wide, and many differences are not statistically distinguishable. The detector is near-perfect in its training scene but weaker in a new one, and it is untested on real camera images. Next, we'd compare against a vision-only policy, try training with corruption augmentation, corrupt one camera at a time, and turn the detector into a runtime monitor."

## Slide 11: Thank You!

- **Presenter / time:** William, 0:15
- **Source:** REUSE (midterm slide 13)
- **Changes:** keep "Thank You!". Under it, add two lines in a smaller font:
  - **Try the app:** https://robosight.streamlit.app/
  - **Code and data:** https://github.com/jutrasd/CPE-595-Project---VLA-Robustness-Under-Environmental-Noise
- **Visual:** none; the URLs are the content.
- **Speaker notes:** "Thank you. The app is live at robosight.streamlit.app, and all of our code, data and results are in the repo. We're happy to take questions."

---

## Visual assets checklist (insert by hand)

All four files exist in the repo:

| Slide | File | Notes |
|---|---|---|
| 2 | `results/pitch/clean_vs_motion_blur_s5.png` | New for the final pitch, 1040×568. Regenerate with `python scripts/make_pitch_figure.py`. |
| 5 | `results/plots/smolvla_degradation.png` | Already on midterm slide 8 |
| 6 | `results/detector/confusion_kind.png` | Test split |
| 7 | `results/frame_grid.png` | Already on midterm slide 7 |
| 7 | TODO: backup demo video (2:30) | Not recorded yet |

Slides 1, 4 and 10 keep the midterm's own image and diagrams. Slides 3, 8 and 9 use shapes and icons drawn in PowerPoint.

## Demo plan

- **Plan:** demo live, with the recorded 2:30 video embedded on slide 7 as a backup.
- **Risk, a sleeping app:** Streamlit Community Cloud apps go to sleep when idle, and waking one can take a while. Open https://robosight.streamlit.app/ about 10 minutes before presenting, click through all five tabs once (this also loads the detector), and leave the tab open.
- **Risk, venue Wi-Fi:** if the page doesn't respond within about 10 seconds during the demo, switch to the backup video without troubleshooting. Narrate the same 4 steps over it, at the same 2:30.
- **Rehearse with a timer:** demo step 4 is the easiest to overrun.
- **Upload fallback:** pick a sample frame in "Check an image". Don't upload a file live; a sample frame is faster and always works.

## Open TODOs before the final

- Confirm the final subtitle on slide 1, and add the presentation date.
- Record the 2:30 backup demo video and embed it on slide 7.
- Check that https://robosight.streamlit.app/ still loads on the day, from both a laptop and a phone.
- Team review of the slide 5 and slide 6 wording against the repo numbers.
- Rehearse with a timer. Each presenter should land within about 10 seconds of 3:15.

## Sources for numbers in this brief

- **SmolVLA success rates and confidence intervals:** `results/summary.csv`.
- **Detector test accuracy, chance and error counts:** `results/detector/metrics.json` and `results/detector/predictions_test.csv`.
- **Unfamiliar-scene accuracy, training losses and training time:** `docs/SETUP_NOTES.md` (the F2 sections).
- **CRT figures:** π0.5 and SmolVLA under occlusion come from `docs/SETUP_NOTES.md` ("Published collapse under corruption"), from arXiv 2602.01158, Table II. The restoration costs come from `docs/midterm_report.md` (slide 2, checked against the paper):
  - Clean SmolVLA 43.0% → 33.0% with restoration.
  - About 32 hours of training: 1 day 8 h 14 min, shown on the midterm as ">32hrs".
- **Memory leak (0.12 GB per episode, episode 36):** midterm slide 10 and `docs/SETUP_NOTES.md`.
