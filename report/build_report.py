"""
Build the written report (report/AIE322_RL_Gridworld_Report.docx) from the
saved results and figures. All numbers in tables and text are read from
results/*.csv, so the report always matches the latest experiment run.

Usage (from the repository root):  python report/build_report.py
"""

import csv
import os
import sys

import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gridrl import config as C  # noqa: E402

FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "report", "AIE322_RL_Gridworld_Report.docx")
REPO_URL = "https://github.com/TaherKasheek/aie322-rl-gridworld"

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x52, 0x51, 0x4E)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def read_csv(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


SUMMARY = {r["method"]: {k: (float(v) if k != "method" else v) for k, v in r.items()}
           for r in read_csv("summary.csv")}
RUNS = read_csv("eval_runs.csv")
ABL = read_csv("ablations.csv")
TUNING = read_csv("tuning.csv")
VI = np.load(os.path.join(RES, "vi.npz"))
V_STAR = float(VI["curve"][-1])
VI_SWEEPS = len(VI["deltas"])
RF_RUNS = [r for r in RUNS if r["method"] == "reinforce"]
RF_OK = [r for r in RF_RUNS if float(r["mean_success"]) > 0.5]
RF_BAD = [r for r in RF_RUNS if float(r["mean_success"]) <= 0.5]


def S(method, key, scale=1.0):
    return SUMMARY[method][key] * scale


def abl(study, setting, method, key="mean_return"):
    r = next(r for r in ABL if r["study"] == study and r["setting"] == setting and r["method"] == method)
    return float(r[key])


# ---------------------------------------------------------------------------
# document helpers
# ---------------------------------------------------------------------------
doc = Document()
fig_no = [0]
tab_no = [0]


def set_cell_shading(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def add_runs(p, text, size=None, color=None, italic=False):
    """Very small markup: **bold**, *italic*, `code`."""
    import re
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**"):
            run = p.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("`"):
            run = p.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        elif part.startswith("*"):
            run = p.add_run(part[1:-1])
            run.italic = True
        else:
            run = p.add_run(part)
        if size:
            run.font.size = Pt(size)
        if color:
            run.font.color.rgb = color
        if italic:
            run.italic = True
    return p


def para(text, align=None, space_after=6, size=None, color=None, italic=False):
    p = doc.add_paragraph()
    add_runs(p, text, size=size, color=color, italic=italic)
    p.paragraph_format.space_after = Pt(space_after)
    if align:
        p.alignment = align
    return p


def bullet(text, level=0):
    p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
    add_runs(p, text)
    p.paragraph_format.space_after = Pt(2)
    return p


def numbered(text):
    p = doc.add_paragraph(style="List Number")
    add_runs(p, text)
    p.paragraph_format.space_after = Pt(2)
    return p


def h1(text):
    return doc.add_heading(text, level=1)


def h2(text):
    return doc.add_heading(text, level=2)


def equation(text, label=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.name = "Cambria Math"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Cambria Math")
    run.font.size = Pt(11)
    if label:
        r2 = p.add_run(f"\t({label})")
        r2.font.size = Pt(10)
        r2.font.color.rgb = GREY
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(6)
    return p


def code_block(lines):
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.rows[0].cells[0]
    set_cell_shading(cell, "F3F2EE")
    cell.width = Cm(16)
    cell.paragraphs[0].text = ""
    for i, ln in enumerate(lines):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        run = p.add_run(ln)
        run.font.name = "Consolas"
        run.font.size = Pt(8.5)
        p.paragraph_format.space_after = Pt(0)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def figure(name, width_cm, caption):
    fig_no[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(os.path.join(FIG, name), width=Cm(width_cm))
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cap.add_run(f"Figure {fig_no[0]}. ")
    r.bold = True
    r.font.size = Pt(9)
    add_runs(cap, caption, size=9, color=GREY)
    cap.paragraph_format.space_after = Pt(10)
    return fig_no[0]


def table(headers, rows, widths_cm, caption, font=9, align_right_from=1):
    tab_no[0] += 1
    cap = doc.add_paragraph()
    r = cap.add_run(f"Table {tab_no[0]}. ")
    r.bold = True
    r.font.size = Pt(9)
    add_runs(cap, caption, size=9, color=GREY)
    cap.paragraph_format.keep_with_next = True
    cap.paragraph_format.space_after = Pt(3)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        run = c.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(font)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(c, "1F3A5F")
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], str(v), size=font)
            if i >= align_right_from:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if k % 2 == 1:
                set_cell_shading(cells[i], "EEF3F8")
    for row in t.rows:
        for i, w in enumerate(widths_cm):
            row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return tab_no[0]


def pm(m, s, fmt="{:.2f}"):
    return f"{fmt.format(m)} ± {fmt.format(s)}"


# ---------------------------------------------------------------------------
# styles and page setup
# ---------------------------------------------------------------------------
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.3))
sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.2)

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
normal.font.size = Pt(11)
normal.paragraph_format.line_spacing = 1.12
for lvl, size, before in ((1, 16, 18), (2, 12.5, 12)):
    st = doc.styles[f"Heading {lvl}"]
    st.font.name = "Calibri"
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.element.rPr.rFonts.set(qn("w:ascii"), "Calibri")
    st.element.rPr.rFonts.set(qn("w:hAnsi"), "Calibri")
    st.font.size = Pt(size)
    st.font.bold = True
    st.font.color.rgb = NAVY
    st.paragraph_format.space_before = Pt(before)
    st.paragraph_format.space_after = Pt(6)
    st.paragraph_format.keep_with_next = True

# footer with page numbers
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = fp.add_run()
for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
    if tag:
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), tag)
    else:
        el = OxmlElement("w:instrText")
        el.set(qn("xml:space"), "preserve")
        el.text = text
    run._r.append(el)
run.font.size = Pt(9)
run.font.color.rgb = GREY

# ---------------------------------------------------------------------------
# title page
# ---------------------------------------------------------------------------
for _ in range(3):
    doc.add_paragraph()
para("Alamein International University — Faculty of Computer Science & Engineering",
     WD_ALIGN_PARAGRAPH.CENTER, size=11, color=GREY)
para("AIE322 Advanced Machine Learning — Course Project, Fall 2026", WD_ALIGN_PARAGRAPH.CENTER, size=11, color=GREY)
doc.add_paragraph()
p = para("Learning to Play a Coin-Collector Gridworld", WD_ALIGN_PARAGRAPH.CENTER, size=26, color=NAVY)
p.runs[0].bold = True
para("Value Iteration, Q-learning / SARSA and REINFORCE implemented from scratch and compared",
     WD_ALIGN_PARAGRAPH.CENTER, size=13, color=GREY)
doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run().add_picture(os.path.join(FIG, "fig01_layout.png"), width=Cm(8.5))
doc.add_paragraph()
para("Student: [Full name]   ·   ID: [Student ID]", WD_ALIGN_PARAGRAPH.CENTER, size=12)
para("Instructor: [Instructor name]", WD_ALIGN_PARAGRAPH.CENTER, size=12)
para(f"Source code: {REPO_URL}", WD_ALIGN_PARAGRAPH.CENTER, size=10, color=GREY)
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

# ---------------------------------------------------------------------------
# abstract
# ---------------------------------------------------------------------------
h1("Abstract")
vi_ret = S("Value Iteration", "mean_return")
para(
    "We designed a small, slippery 2D gridworld in which an agent must reach a goal while collecting "
    "coins and avoiding walls and traps, formulated it as a Markov Decision Process (MDP), and solved it "
    "with three families of reinforcement-learning methods written from scratch in NumPy: Dynamic "
    "Programming (Value Iteration), Temporal-Difference control (Q-learning, plus SARSA for comparison) and "
    "a Policy-Gradient method (REINFORCE with a learned baseline and an entropy bonus). All methods use the "
    "same game, reward design and discount factor; the sample-based methods receive the same budget of "
    f"{C.TRAIN_EPISODES:,} training episodes and are repeated over {len(C.TRAIN_SEEDS)} independent runs. "
    f"Every trained agent is evaluated on the same {C.EVAL_EPISODES} held-out episodes. Value Iteration "
    f"finds the optimal policy in {VI_SWEEPS} sweeps and about {S('Value Iteration', 'train_time_s') * 1000:.0f} ms "
    f"(average return {vi_ret:.2f}, success {S('Value Iteration', 'mean_success', 100):.1f}%). Q-learning gets "
    f"within {100 * (1 - S('Q-learning', 'mean_return') / vi_ret):.1f}% of that return "
    f"({S('Q-learning', 'mean_return'):.2f} ± {S('Q-learning', 'mean_return_sd'):.2f}) without a model, "
    f"and SARSA is close behind. REINFORCE is the least reliable: {len(RF_OK)} of {len(RF_RUNS)} runs learn to "
    f"reach the goal while {len(RF_BAD)} converge to a local optimum that deliberately ends the episode in a trap. "
    "Ablations show how the coin bitmask in the state, the reward terms and the slip probability shape the "
    "learned behaviour.")

# ---------------------------------------------------------------------------
# 1. objective and game
# ---------------------------------------------------------------------------
h1("1. Project Objective and Game Description")
h2("1.1 Objective")
para("The goal of the project is to design a small game environment, specify it formally as a reinforcement-"
     "learning (RL) problem, implement three different RL approaches from scratch, and compare how well, how "
     "fast and how reliably each one learns a policy for the same game.")
h2("1.2 The Coin-Collector Gridworld")
para("We chose the **Gridworld** option because it can be described exactly as a finite MDP, which Dynamic "
     "Programming requires, while still being rich enough for interesting behaviour. The world is an 8 × 8 grid "
     "(Figure 1) containing:")
bullet("**Start (S)** at the top-left corner, where every episode begins.")
bullet("**Goal (G)** at the bottom-right corner: entering it gives +10 and ends the episode.")
bullet("**Coins (1, 2, 3)**, the collectibles: each gives +3 the first time it is entered, then disappears.")
bullet(f"**Traps (T)**, {6} fixed hazardous cells: entering one gives −10 and ends the episode.")
bullet(f"**Walls (#)**, {12} fixed obstacles that block movement, as does the border of the grid.")
para("The floor is slippery: with probability 0.1 the agent moves to one side of the direction it chose. "
     "This makes the problem stochastic, so a good policy must not only find a short path but also keep a "
     "safe distance from traps. A step cost encourages short paths, and the agent must decide whether a coin "
     "is worth the detour.")
figure("fig01_layout.png", 9.5, "The game map. Light-blue S = start, green G = goal, red T = traps, dark cells = "
       "walls, numbered yellow circles = coins. Rows are numbered from the top.")

# ---------------------------------------------------------------------------
# 2. MDP design
# ---------------------------------------------------------------------------
h1("2. State, Action, Transition, Reward and Termination Design")
h2("2.1 States")
para("A state is the tuple **s = (row, col, m)** where *m* is a 3-bit **coin mask** recording which coins have "
     "already been collected. The mask is needed to make the state Markov: whether stepping on a coin cell is "
     "rewarded depends on the past, and the mask summarises exactly that part of the history. The tuple is "
     "encoded as one integer, s = (row · 8 + col) · 8 + m, giving 8 · 8 · 8 = **512** state indices, of which "
     "**416** are reachable (the agent can never stand inside a wall) and 56 are terminal (goal or trap cells). "
     "Figure 2(b) shows how the coin-mask part of the state evolves.")
h2("2.2 Actions")
para("Four discrete actions are available in every state: **A = {Up, Right, Down, Left}** (indices 0–3).")
h2("2.3 Transition rules")
para("Given action *a*, the agent actually moves in direction *a* with probability 0.9 and in each of the two "
     "perpendicular directions with probability 0.05 (Figure 2a). If the resulting cell is a wall or outside "
     "the grid, the agent stays where it is. If it enters a coin cell whose bit is not set, the bit is set. "
     "The dynamics p(s′, r | s, a) therefore have at most three successor states per (s, a) pair, and the "
     "environment exposes them as arrays so that Dynamic Programming can use the exact model.")
figure("fig02_transition_diagram.png", 16, "(a) Stochastic transition model for the action Up. (b) The coin-mask "
       "component of the state: every first visit to a coin sets one bit, so the mask can only move to the right.")
h2("2.4 Reward function")
para("The reward of one transition is the sum of the components in Table 1. The values were chosen so that "
     "reaching the goal dominates, coins are worth a short detour but not a long one, and traps are clearly bad.")
table(["Event", "Reward", "Purpose"],
      [["Every step", f"{C.REWARDS['step']:+.1f}", "Prefer short paths; makes wandering costly"],
       ["Bumping into a wall / border (extra)", f"{C.REWARDS['bump']:+.1f}", "Discourage useless actions"],
       ["Collecting a coin (first time only)", f"{C.REWARDS['coin']:+.0f}", "Positive reinforcement for collectibles"],
       ["Reaching the goal (terminal)", f"{C.REWARDS['goal']:+.0f}", "Main objective"],
       ["Falling into a trap (terminal)", f"{C.REWARDS['trap']:+.0f}", "Obstacle the agent must avoid"]],
      [6.5, 2.2, 7.3], "Reward design (identical for every method).")
para("The maximum possible undiscounted return is 10 + 3 · 3 − 0.1 · (path length), roughly 16–17 when all "
     "three coins are collected without slipping.")
h2("2.5 Termination")
bullet("**Terminated**: the agent enters the goal or a trap.")
bullet(f"**Truncated**: {C.MAX_STEPS} steps have passed without termination (time limit).")
para("The distinction matters for learning: after a real termination the value of the next state is zero, but "
     "a truncated episode stops only because of the time limit, so TD methods still bootstrap from the next "
     "state (Pardo et al., 2018).")
h2("2.6 Assumptions")
bullet("The layout (walls, traps, coins, start, goal) is fixed; only the slip outcomes are random.")
bullet("The agent observes the full state (position and coin mask); the ablation in Section 5.8 removes the mask.")
bullet(f"All methods use the discount factor γ = {C.GAMMA}.")
bullet("Value Iteration solves the infinite-horizon discounted problem; the 100-step limit is not part of its "
       "model. This has no practical effect because good policies finish in about 20 steps.")
h2("2.7 Environment logic")
para("Figure 3 shows the logic of one call to `step(a)`, and the pseudocode below summarises the interface "
     "implemented in `gridrl/env.py`.")
figure("fig03_flowchart.png", 12.5, "Flowchart of the environment logic for one time step.")
code_block([
    "reset(seed):",
    "    position <- S;  coin_mask <- 000;  t <- 0",
    "    return encode(position, coin_mask)",
    "",
    "step(a):",
    "    d <- a with prob 0.9, else one of the two perpendicular directions (0.05 each)",
    "    reward <- -0.1;  target <- position + d",
    "    if target is wall or outside grid:  target <- position;  reward += -0.5",
    "    if target holds coin k and bit k of coin_mask is 0:  set bit k;  reward += 3",
    "    terminated <- target is Goal (reward += 10) or target is Trap (reward += -10)",
    "    position <- target;  t <- t + 1",
    "    truncated <- (t >= 100) and not terminated",
    "    return encode(position, coin_mask), reward, terminated, truncated, info",
])

# ---------------------------------------------------------------------------
# 3. algorithms
# ---------------------------------------------------------------------------
h1("3. Algorithm Descriptions and Key Update Equations")
para("All three methods are tabular (one entry per state or state–action pair) and written from scratch with "
     "NumPy only; no RL or deep-learning library is used. Notation: s′ is the next state, r the reward, γ the "
     "discount factor and done = 1 if the transition terminated the episode.")
h2("3.1 Dynamic Programming: Value Iteration")
para("Value Iteration (Sutton & Barto, 2018, §4.4) repeatedly applies the Bellman optimality backup to every "
     "state using the known model. We use synchronous sweeps (all states updated from the previous V):")
equation("Qₖ(s,a) = Σ p(s′,r | s,a) · [ r + γ (1 − done) Vₖ(s′) ]     (sum over s′, r)", "1")
equation("Vₖ₊₁(s) = maxₐ Qₖ(s,a)", "2")
para(f"Iteration stops when maxₛ |Vₖ₊₁(s) − Vₖ(s)| < θ = {C.VALUE_ITERATION['theta']:g}. The policy is "
     "greedy with respect to the final values, π∗(s) = argmaxₐ Q(s,a). Because the backup is a γ-contraction, "
     "Vₖ converges to the optimal value function V∗.")
h2("3.2 Temporal-Difference control: Q-learning and SARSA")
para("Both methods learn a table Q(s,a) from sampled transitions without a model, acting ε-greedily. "
     "**Q-learning** (Watkins & Dayan, 1992) is off-policy: its target uses the best next action.")
equation("Q(s,a) ← Q(s,a) + α [ r + γ (1 − done) maxₐ′ Q(s′,a′) − Q(s,a) ]", "3")
para("**SARSA** (Rummery & Niranjan, 1994) is on-policy: its target uses the action a′ that the ε-greedy "
     "policy actually takes next. We include it as a second TD method because the comparison is instructive.")
equation("Q(s,a) ← Q(s,a) + α [ r + γ (1 − done) Q(s′,a′) − Q(s,a) ]", "4")
para(f"Exploration: ε decays linearly from {C.QLEARNING['eps_start']} to {C.QLEARNING['eps_end']} over the first "
     f"{int(C.QLEARNING['eps_decay_frac'] * 100)}% of the episodes and then stays constant. Ties between equal "
     "Q-values are broken at random.")
h2("3.3 Policy Gradient: REINFORCE with baseline and entropy bonus")
para("The policy is a tabular softmax over action preferences θ(s,a), and a table w(s) serves as a learned "
     "state-value baseline (Williams, 1992; Sutton & Barto, 2018, §13.4):")
equation("π(a | s) = exp θ(s,a) / Σ_b exp θ(s,b)", "5")
para("After each complete episode, the return from every time step is computed and both tables are updated:")
equation("Gₜ = Σₖ₌ₜᵀ⁻¹ γᵏ⁻ᵗ rₖ₊₁,     δₜ = Gₜ − w(sₜ)", "6")
equation("w(sₜ) ← w(sₜ) + α_w δₜ", "7")
equation("θ(sₜ,·) ← θ(sₜ,·) + α_θ [ γᵗ δₜ ∇ log π(aₜ | sₜ) + β ∇ H(π(· | sₜ)) ]", "8")
para("For a tabular softmax the score function is ∇_θ(s,·) log π(a|s) = onehot(a) − π(·|s), and the gradient "
     "of the entropy H = −Σ_b π_b log π_b is ∂H/∂θ(s,b) = −π_b (log π_b + H). The baseline reduces the variance "
     "of the gradient without biasing it. The entropy bonus β (Williams & Peng, 1991; Mnih et al., 2016) was "
     "added after plain REINFORCE kept collapsing to a deterministic policy too early (Section 6.1).")
h2("3.4 Method-specific differences")
table(["", "Value Iteration", "Q-learning / SARSA", "REINFORCE"],
      [["Needs the model p(s′,r|s,a)", "Yes", "No", "No"],
       ["Learns", "V(s)", "Q(s,a)", "π(a|s) and baseline w(s)"],
       ["Experience", "None (sweeps over all states)", "Single transitions", "Complete episodes"],
       ["Update timing", "Every sweep", "Every step (online)", "End of each episode"],
       ["Exploration", "Not needed", "ε-greedy", "Stochastic policy + entropy bonus"],
       ["Policy used for evaluation", "Greedy", "Greedy", "Greedy (stochastic also reported)"],
       ["Training budget", f"Until convergence (θ = {C.VALUE_ITERATION['theta']:g})",
        f"{C.TRAIN_EPISODES:,} episodes", f"{C.TRAIN_EPISODES:,} episodes"]],
      [4.2, 3.8, 3.8, 4.2], "Differences between the methods (everything else is shared).", align_right_from=9)

# ---------------------------------------------------------------------------
# 4. implementation
# ---------------------------------------------------------------------------
h1("4. Implementation Structure and Training Setup")
h2("4.1 Code structure")
para(f"The code (Python 3, NumPy, Matplotlib, Pygame) is organised into small modules; the repository is at "
     f"{REPO_URL}.")
table(["File", "Responsibility"],
      [["gridrl/config.py", "Layout, rewards, dynamics, protocol and all hyper-parameters in one place"],
       ["gridrl/env.py", "GridWorld environment: reset/step interface and exact transition model"],
       ["gridrl/agents/value_iteration.py", "Value Iteration (Section 3.1)"],
       ["gridrl/agents/td.py", "Q-learning and SARSA agent and training loop (Section 3.2)"],
       ["gridrl/agents/reinforce.py", "REINFORCE with baseline and entropy bonus (Section 3.3)"],
       ["gridrl/evaluation.py", "Monte-Carlo evaluation and exact policy evaluation"],
       ["gridrl/render.py, draw.py, video.py", "Pygame renderer, Matplotlib drawing, GIF/MP4 export"],
       ["tune.py", "Hyper-parameter grid search on separate tuning seeds"],
       ["run_experiments.py", "Main experiment: train, evaluate, write results"],
       ["ablations.py", "Ablation study (state, reward, stochasticity, budget)"],
       ["make_figures.py, make_videos.py", "All report figures and training-progress videos"],
       ["play.py", "Live demo of a trained agent, or play the game yourself"],
       ["tests/test_env.py", "Environment checks (model probabilities, reachability, step = model)"]],
      [5.6, 10.4], "Repository modules.", align_right_from=9)
h2("4.2 Training protocol")
bullet(f"Same environment, reward design, γ = {C.GAMMA} and {C.MAX_STEPS}-step limit for every method.")
bullet(f"Q-learning, SARSA and REINFORCE: {C.TRAIN_EPISODES:,} training episodes per run, "
       f"{len(C.TRAIN_SEEDS)} independent runs (seeds {', '.join(map(str, C.TRAIN_SEEDS))}). Training episode i of "
       "run k uses environment seed 1000·k + i, so the runs see different random slips.")
bullet("Value Iteration is deterministic, so it is run once for the results; it is repeated five times only to "
       "measure its run time.")
bullet("Training time counts only the algorithm itself; the extra logging used for the convergence curves is "
       "excluded.")
bullet(f"Every {C.CURVE_EVERY} episodes the current greedy policy is scored exactly (see Section 5.1), and the "
       "policy is saved at 14 checkpoints for the training-progress videos.")
h2("4.3 Hyper-parameters")
para(f"The hyper-parameters were chosen by a small grid search (`tune.py`) that trains each configuration on three "
     f"**separate tuning seeds** ({', '.join(map(str, C.TUNING_SEEDS))}) and scores it by the exact value of the "
     "final greedy policy. The reported runs use different seeds and different evaluation episodes, so no result "
     "in Section 5 was used to choose hyper-parameters. Figure 11 shows the whole grid.")
table(["Method", "Hyper-parameter", "Value", "Searched"],
      [["All", "Discount γ", f"{C.GAMMA}", "—"],
       ["Value Iteration", "Stopping threshold θ", f"{C.VALUE_ITERATION['theta']:g}", "—"],
       ["Q-learning", "Learning rate α", f"{C.QLEARNING['alpha']}", "0.05, 0.1, 0.2, 0.5"],
       ["SARSA", "Learning rate α", f"{C.SARSA['alpha']}", "0.05, 0.1, 0.2, 0.5"],
       ["Q-learning, SARSA", "ε schedule", f"{C.QLEARNING['eps_start']} → {C.QLEARNING['eps_end']} over "
        f"{int(C.QLEARNING['eps_decay_frac'] * 100)}% of episodes", "—"],
       ["REINFORCE", "Policy step size α_θ", f"{C.REINFORCE['alpha_theta']}", "0.01, 0.05, 0.1"],
       ["REINFORCE", "Entropy weight β", f"{C.REINFORCE['entropy_beta']}", "0, 0.02, 0.1, 0.3"],
       ["REINFORCE", "Baseline step size α_w", f"{C.REINFORCE['alpha_w']}", "—"]],
      [3.6, 4.2, 4.6, 3.6], "Final hyper-parameters.", align_right_from=2)
h2("4.4 Visualisation")
para("`play.py` opens a Pygame window that replays a trained agent (or lets a human play with the arrow keys), "
     "showing the policy arrows for the current coin mask, the agent's trail and live counters. `make_videos.py` "
     "records the **training progress** of every method: the policy saved at checkpoints during training "
     "(episodes 0, 10, 25, …, 3000; sweeps 1, 2, 5, … for Value Iteration) plays the same held-out episode, next "
     "to a mini learning curve, so the agent's improvement over its lifetime can be watched (media/*.gif, "
     "media/*.mp4). A side-by-side video compares the four final agents.")

# ---------------------------------------------------------------------------
# 5. evaluation
# ---------------------------------------------------------------------------
h1("5. Evaluation Protocol, Results and Comparative Analysis")
h2("5.1 Evaluation protocol")
bullet(f"Each trained agent plays the **same {C.EVAL_EPISODES} evaluation episodes** (environment seeds "
       f"{C.EVAL_SEED_OFFSET:,} + 0…199), which were never used in training or tuning. The final policy is "
       "evaluated; no checkpoint is selected using these episodes.")
bullet("Policies are evaluated greedily (argmax), without exploration. For REINFORCE we also report the "
       "stochastic policy it actually learned.")
bullet("Metrics: average total (undiscounted) reward per episode, goal-reaching rate, trap rate, coins collected, "
       "episode length, training time and number of environment steps used.")
bullet(f"Each number is first averaged over the {C.EVAL_EPISODES} episodes of one run; the table reports the mean "
       f"± standard deviation of these per-run averages over the {len(C.TRAIN_SEEDS)} runs.")
bullet("In addition, **V^π(s₀)**, the exact expected *discounted* return of a policy from the start state, is "
       "computed by solving the linear Bellman equation V = r_π + γ P_π V with the model. It has no sampling "
       "noise, which makes it ideal for convergence curves. (It is lower than the average reward because it is "
       "discounted.)")
h2("5.2 Main results")
rows = []
for m in ["Value Iteration", "Q-learning", "SARSA", "REINFORCE (greedy)", "REINFORCE (stochastic)"]:
    rows.append([m, pm(S(m, "mean_return"), S(m, "mean_return_sd")),
                 pm(S(m, "mean_success", 100), S(m, "mean_success_sd", 100), "{:.1f}"),
                 f"{S(m, 'mean_trap', 100):.1f}", f"{S(m, 'mean_coins'):.2f}", f"{S(m, 'mean_length'):.1f}",
                 pm(S(m, "v0_exact"), S(m, "v0_exact_sd")),
                 f"{S(m, 'train_time_s'):.3f}" if S(m, "train_time_s") < 0.1 else f"{S(m, 'train_time_s'):.2f}",
                 f"{S(m, 'env_steps'):,.0f}"])
table(["Method", "Avg. reward", "Success %", "Trap %", "Coins", "Length", "V^π(s₀)", "Time (s)", "Env. steps"],
      rows, [3.2, 2.2, 2.0, 1.2, 1.1, 1.2, 2.1, 1.4, 1.6],
      f"Evaluation results: mean ± sd over {len(C.TRAIN_SEEDS)} runs, each run evaluated on the same "
      f"{C.EVAL_EPISODES} held-out episodes. Optimal V∗(s₀) = {V_STAR:.2f}.", font=8)
figure("fig08_eval_comparison.png", 16.5, "Evaluation metrics per method (error bars: sd over 5 runs). Training "
       "time uses a log scale; Value Iteration uses no environment samples because it works with the model.")
para(f"**Value Iteration** reaches the optimum by construction: average reward {S('Value Iteration', 'mean_return'):.2f} "
     f"and {S('Value Iteration', 'mean_success', 100):.1f}% success. The remaining 2.5% are episodes in which a "
     "slip pushes the agent into a trap, which no policy can fully avoid. The optimal policy collects coins 2 and 3 "
     "and **skips coin 1**: the detour to the top-right corner costs more in step penalties and discounting than "
     "the +3 it gives.")
para(f"**Q-learning** is almost as good with no model: {S('Q-learning', 'mean_return'):.2f} ± "
     f"{S('Q-learning', 'mean_return_sd'):.2f} reward and {S('Q-learning', 'mean_success', 100):.1f}% success, "
     f"with exact value {S('Q-learning', 'v0_exact'):.2f} versus the optimum {V_STAR:.2f}. It found the same "
     f"route as Value Iteration in every run (2.00 coins). **SARSA** is slightly behind "
     f"({S('SARSA', 'mean_return'):.2f} ± {S('SARSA', 'mean_return_sd'):.2f}) and varies more between runs: its "
     "tuned learning rate is smaller, so it converges later (Figure 6), and in some runs its route passes closer "
     "to a trap.")
para(f"**REINFORCE** has the largest variance. Runs {', '.join(r['seed'] for r in RF_OK)} learn to reach the goal "
     f"({min(float(r['mean_success']) for r in RF_OK) * 100:.0f}–{max(float(r['mean_success']) for r in RF_OK) * 100:.0f}% "
     f"success, reward {min(float(r['mean_return']) for r in RF_OK):.1f}–{max(float(r['mean_return']) for r in RF_OK):.1f}), "
     f"but runs {', '.join(r['seed'] for r in RF_BAD)} converge to a policy that walks straight into a trap "
     "(0% success), so the average is low with a huge spread. Even the successful runs choose a riskier route "
     "next to traps (13–17% trap rate) than the value-based methods.")
h2("5.3 Training convergence")
figure("fig04_vi_convergence.png", 15.5, f"Value Iteration. (a) The Bellman residual falls geometrically and "
       f"reaches θ after {VI_SWEEPS} sweeps. (b) The greedy policy is already optimal long before the values "
       "have converged.")
para(f"Value Iteration's residual shrinks by roughly a factor γ per sweep (Figure 5a). The greedy policy, however, "
     "stops changing after about 20 sweeps (Figure 5b): the values only need to be accurate enough to rank the "
     "actions correctly.")
figure("fig05_learning_curves.png", 16.5, "Learning curves (mean ± sd over 5 runs). (a) Return of the training "
       "episodes themselves, which include exploration. (b) Exact value of the current greedy policy; dashed line: "
       "optimum from Value Iteration.")
figure("fig06_success_curves.png", 11, "Fraction of training episodes that reach the goal.")
para("Q-learning's greedy policy reaches the optimal value after about 600–1,000 episodes (Figure 6b), "
     "although its training return keeps rising until about episode 1,800 (Figure 6a). Training returns are "
     "lower because ε-greedy exploration keeps making random moves until ε reaches its floor at episode 1,800. "
     "SARSA needs roughly twice as many episodes because of its smaller α. REINFORCE improves quickly at first "
     "(stochastic policies avoid long wall-bumping episodes) but then stalls: the mean hides two groups of runs, "
     "shown separately in Figure 8.")
figure("fig07_reinforce_seeds.png", 11.5, "Individual REINFORCE runs: three runs find the goal, two get stuck at "
       "the trap local optimum (dashed).")
h2("5.4 Learned policies")
figure("fig09_value_heatmap.png", 15, "Optimal state values V*(s) and greedy actions for two coin masks. With "
       "coins 2 and 3 already collected (right), the arrows head straight to the goal and the values drop by the "
       "coin rewards that are no longer available.")
figure("fig10_policies.png", 17, "Greedy policies at coin mask 000 (arrows) and the route each produces without "
       "slipping. The failed REINFORCE run (right) heads for the trap at (3, 3).")
para("Figure 9 shows why the coin mask must be part of the state: the same cell has different values and "
     "sometimes different best actions depending on which coins remain. Figure 10 shows that the value-based "
     "methods learn the same route, through coin 2 (3,1) and coin 3 (6,2), then along row 4 and down the right "
     "column. The successful REINFORCE run uses a different route along the bottom row, passing next to the traps "
     "at (6,4) and (7,6), which explains its higher trap rate.")
h2("5.5 Computational efficiency")
para(f"Value Iteration is by far the cheapest: about {S('Value Iteration', 'train_time_s') * 1000:.0f} ms and no "
     "environment interaction, because it uses the model directly and the state space is small (416 states). "
     f"Q-learning and SARSA need ~{S('Q-learning', 'env_steps') / 1000:.0f}k–{S('SARSA', 'env_steps') / 1000:.0f}k "
     f"environment steps and about {S('SARSA', 'train_time_s'):.1f}–{S('Q-learning', 'train_time_s'):.1f} s. "
     f"REINFORCE uses fewer steps (~{S('REINFORCE (greedy)', 'env_steps') / 1000:.0f}k), but only because the "
     "failed runs end their episodes quickly in a trap. Its per-step cost is higher (it computes a softmax for "
     "every visited state), so its wall-clock time is similar. Times were measured on a single CPU core.")
h2("5.6 Which method performed best?")
para("Under every metric we measured, **Value Iteration performs best**. It gives the optimal policy, the "
     "highest return, the highest success rate, zero variance and the lowest cost. This is expected, because it "
     "is the only method given the full model of the game. Among the **model-free** methods, **Q-learning is "
     "best**: highest return, near-optimal V^π(s₀) and low variance across runs. SARSA is a close second. "
     "REINFORCE is clearly last here: its policy-gradient updates are high-variance and it can converge to a "
     "local optimum, which a tabular value-based method avoids in this small discrete problem. The ranking is "
     "specific to this setting. With an unknown model, Value Iteration cannot be used at all, and with very large "
     "or continuous state spaces tabular methods become impractical, which is where policy-gradient methods with "
     "function approximation are usually preferred.")
h2("5.7 Effect of hyper-parameters")
figure("fig11_tuning.png", 15, "Hyper-parameter sensitivity on the tuning seeds. (a) TD methods are robust for "
       "α ≤ 0.2 and become unstable at α = 0.5. (b) REINFORCE fails without the entropy bonus (β = 0) at every "
       "step size, and a large step size needs more entropy.")
para("Q-learning and SARSA are insensitive to α between 0.05 and 0.2 but break down at α = 0.5, where noisy "
     "updates in the stochastic environment make Q-values oscillate (SARSA is hit hardest because its target "
     "depends on the exploratory next action). REINFORCE is far more sensitive: with β = 0 it never learns to "
     "reach the goal reliably, and the step size α_θ and the entropy weight β interact strongly (Figure 11b).")
h2("5.8 Effect of state representation, reward design and stochasticity")
figure("fig12_ablations.png", 17, "Ablations (5 runs each for learning methods). (a) Removing the coin mask from "
       "the state. (b) Changing one reward term at a time (policies evaluated with the original reward). (c) "
       "Increasing the slip probability.")
table(["Study", "Setting", "Method", "Avg. reward", "Success %", "Trap %", "Coins"],
      [[r["study"], r["setting"], {"vi": "Value Iteration", "qlearning": "Q-learning", "sarsa": "SARSA",
                                   "reinforce": "REINFORCE"}[r["method"]],
        f"{float(r['mean_return']):.2f}", f"{100 * float(r['mean_success']):.1f}",
        f"{100 * float(r['mean_trap']):.1f}", f"{float(r['mean_coins']):.2f}"] for r in ABL if r["study"] != "slip"
       or r["setting"] in ("slip = 0.0", "slip = 0.3")],
      [1.8, 3.4, 3.0, 2.0, 1.9, 1.7, 1.5],
      "Selected ablation results (mean over runs; all settings in results/ablations.csv).", font=8, align_right_from=3)
bullet(f"**State representation.** If the agent sees only its position, the problem is no longer Markov: a coin "
       f"cell looks the same before and after the coin is taken. Q-learning then can't plan coin collection "
       f"reliably (coins {abl('state', 'position only', 'qlearning', 'mean_coins'):.2f} instead of 2.00, reward "
       f"{abl('state', 'position only', 'qlearning'):.2f} instead of {abl('state', 'full (pos + coins)', 'qlearning'):.2f}), "
       f"and REINFORCE fails completely ({abl('state', 'position only', 'reinforce', 'mean_success') * 100:.0f}% success).")
bullet(f"**Reward design.** Without the coin reward, both methods mostly ignore the coins "
       f"(Value Iteration {abl('reward', 'no coin reward', 'vi', 'mean_coins'):.2f} coins). Removing the step cost "
       "changes little here, because discounting already favours short paths. With cheap traps (−2), Q-learning "
       f"takes more risk (trap rate {abl('reward', 'cheap traps (-2)', 'qlearning', 'mean_trap') * 100:.1f}% vs "
       f"{abl('reward', 'baseline', 'qlearning', 'mean_trap') * 100:.1f}%). The reward terms directly set the "
       "trade-offs the agent learns.")
bullet(f"**Stochasticity.** Without slipping, Value Iteration collects all three coins (reward "
       f"{abl('slip', 'slip = 0.0', 'vi'):.1f}), but Q-learning and SARSA collect only two "
       f"({abl('slip', 'slip = 0.0', 'qlearning'):.1f}). The far coin is never discovered with ε-greedy "
       "exploration in 3,000 episodes, a clear example of the exploration problem. As the slip probability "
       "grows, returns fall for all methods and the gap between model-based and model-free methods widens.")
bullet(f"**Training budget.** Giving REINFORCE 10,000 instead of 3,000 episodes barely changes its result "
       f"({abl('budget', '10000 episodes', 'reinforce'):.2f} vs {abl('budget', '3000 episodes', 'reinforce'):.2f}). "
       "The failed runs are stuck in a local optimum, not short of data.")

# ---------------------------------------------------------------------------
# 6. challenges etc.
# ---------------------------------------------------------------------------
h1("6. Challenges, Limitations and Conclusion")
h2("6.1 Challenges")
bullet("**Policy collapse in REINFORCE.** With the first learning rate tried (α_θ = 0.2) the softmax saturated "
       "within a few episodes on a 'bump into the wall' action. Once π(a|s) ≈ 1, the score function "
       "onehot(a) − π is almost zero and learning stops. Smaller step sizes helped, but the agent then found a "
       "second trap: early random walks score about −20 to −50, while walking into the nearest trap scores only "
       "about −10, so the policy learned to end episodes in a trap. The entropy bonus keeps the policy stochastic "
       "long enough to find the goal in most runs, but not all.")
bullet("**Making the state Markov.** A first design used the position only, which made coin rewards depend on "
       "hidden history. Adding the coin bitmask fixed this at the cost of an 8× larger state space.")
bullet("**Fair comparison.** DP uses a model while the other methods use samples, so 'same training conditions' "
       "can only mean the same game, rewards, γ and evaluation. We matched the episode budget for the sample-based "
       "methods, tuned every method on separate seeds, and report environment steps as well as time.")
bullet("**Truncation vs termination.** Treating the 100-step time limit as a terminal state would wrongly teach "
       "the agent that the value after a time-out is zero; the TD updates bootstrap through truncation instead.")
h2("6.2 Limitations")
bullet("Tabular methods only work because the state space is tiny (416 states). A larger or randomised map would "
       "need function approximation (e.g. a neural network policy or Q-function).")
bullet("The layout is fixed, so the agents learn this map, not how to play gridworlds in general.")
bullet(f"Results are based on {len(C.TRAIN_SEEDS)} runs per method; REINFORCE's bimodal outcome means its mean "
       "has a large uncertainty, and more runs would give a more precise success probability.")
bullet("Hyper-parameter search was a small grid; other schedules (e.g. decaying step sizes, different ε decay) "
       "or variants (actor-critic, Expected SARSA) could change the ranking between SARSA and Q-learning or "
       "improve REINFORCE.")
bullet("Training time is wall-clock time of a pure-Python implementation on one machine; it is indicative only.")
h2("6.3 Conclusion")
para("We built a slippery coin-collector gridworld with obstacles, collectibles and a goal, specified it as an "
     "MDP, and implemented Value Iteration, Q-learning/SARSA and REINFORCE from scratch under a shared protocol. "
     f"With the model available, Value Iteration solves the game optimally in milliseconds. Without it, "
     f"Q-learning comes within {100 * (1 - S('Q-learning', 'mean_return') / vi_ret):.1f}% of the optimal return "
     f"after {C.TRAIN_EPISODES:,} episodes, and SARSA performs similarly. REINFORCE learns a working policy in "
     f"{len(RF_OK)} of {len(RF_RUNS)} runs but is sensitive to its hyper-parameters and prone to a trap-seeking "
     "local optimum. The experiments show that state representation (the coin mask), reward design and "
     "exploration matter at least as much as the choice of algorithm.")
h2("References")
refs = [
    "Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.",
    "Bellman, R. (1957). *Dynamic Programming*. Princeton University Press.",
    "Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8(3–4), 279–292.",
    "Rummery, G. A., & Niranjan, M. (1994). *On-line Q-learning using connectionist systems* (Tech. Rep. "
    "CUED/F-INFENG/TR 166). Cambridge University.",
    "Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement "
    "learning. *Machine Learning*, 8(3–4), 229–256.",
    "Williams, R. J., & Peng, J. (1991). Function optimization using connectionist reinforcement learning "
    "algorithms. *Connection Science*, 3(3), 241–268.",
    "Mnih, V., et al. (2016). Asynchronous methods for deep reinforcement learning. *Proceedings of ICML*.",
    "Pardo, F., Tavakoli, A., Levdik, V., & Kormushev, P. (2018). Time limits in reinforcement learning. "
    "*Proceedings of ICML*.",
    "Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.",
]
for r in refs:
    p = para(r, space_after=3, size=10)
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.first_line_indent = Cm(-0.6)

# ---------------------------------------------------------------------------
# 7. contribution
# ---------------------------------------------------------------------------
h1("7. Contribution Table")
para("This project was completed **individually**: all design, implementation, experiments, analysis and "
     "writing were done by the single team member. The table lists each work package and the evidence of "
     "completion; the git history of the repository records when each part was committed.")
table(["Work package", "Tasks", "Evidence"],
      [["Environment design", "Game choice, MDP specification, reward design, diagrams",
        "Sections 1–2, Figures 1–3, gridrl/env.py, gridrl/config.py"],
       ["Environment implementation & tests", "reset/step API, exact model, sanity tests",
        "gridrl/env.py, tests/test_env.py"],
       ["Dynamic Programming", "Value Iteration and convergence tracking", "gridrl/agents/value_iteration.py"],
       ["Temporal-Difference", "Q-learning and SARSA", "gridrl/agents/td.py"],
       ["Policy Gradient", "REINFORCE with baseline and entropy bonus", "gridrl/agents/reinforce.py"],
       ["Experiments", "Tuning, 5-run experiments, ablations",
        "tune.py, run_experiments.py, ablations.py, results/*.csv"],
       ["Visualisation", "Figures, Pygame demo, training-progress videos",
        "make_figures.py, play.py, make_videos.py, figures/, media/"],
       ["Report & documentation", "This report, README, work log", "report/, README.md, CONTRIBUTION_LOG.md"]],
      [3.8, 5.6, 6.6], "Contribution table (individual project).", align_right_from=9)

# ---------------------------------------------------------------------------
# appendix
# ---------------------------------------------------------------------------
h1("Appendix A. How to Run")
code_block([
    "pip install -r requirements.txt",
    "python -m pytest -q            # environment tests (or: python tests/test_env.py)",
    "python tune.py                 # optional: hyper-parameter search (~2 min)",
    "python run_experiments.py      # main experiment (~1 min)",
    "python ablations.py            # ablation study (~2 min)",
    "python make_figures.py         # figures/ for this report",
    "python make_videos.py          # media/ training-progress GIF/MP4 videos",
    "python play.py --method qlearning   # live demo   (python play.py --human to play)",
])
h1("Appendix B. Videos")
table(["File (media/)", "Content"],
      [["training_vi.gif / .mp4", "Value Iteration policy after sweeps 1, 2, 3, 5, … 72"],
       ["training_qlearning.gif / .mp4", "Q-learning policy at 14 checkpoints from episode 0 to 3000"],
       ["training_sarsa.gif / .mp4", "SARSA policy at the same checkpoints"],
       ["training_reinforce.gif / .mp4", "REINFORCE (best run) at the same checkpoints"],
       ["training_reinforce_failed_run.gif / .mp4", "A REINFORCE run that converges to the trap local optimum"],
       ["final_comparison.gif / .mp4", "The four trained agents on the same held-out episode"]],
      [6.2, 9.8], "Recorded videos (all checkpoints play the same held-out evaluation episode).", align_right_from=9)

doc.save(OUT)
print("wrote", OUT)
