"""Rebuild the tables, figures and report from the runs in results/."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit
from task01_environment.environment import random_baseline
from task02_dqn.dqn import load
from task07_dashboard.dashboard import AGENTS, SEEDS, COLORS, policy, ROOT
import torch


def figures():
    torch.set_num_threads(1)
    allruns = pd.concat(
        [
            pd.read_csv(p / "summary.csv").assign(run=p.name)
            for p in sorted(ROOT.iterdir())
            if (p / "summary.csv").exists()
        ]
    )
    main = allruns[allruns.run.str.match("[A-D]")]
    sweep = allruns[~allruns.run.str.match("[A-D]") | (allruns.run == "A7")]
    main.to_csv(ROOT / "ablation.csv", index=False)
    sweep.to_csv(ROOT / "sweep.csv", index=False)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#BBCBD7",
            "text.color": "#162F4D",
            "axes.titleweight": "bold",
            "font.size": 10,
        }
    )

    def save(fig, name):
        fig.savefig(ROOT / (name + ".png"), dpi=130)
        plt.close(fig)

    scores, obs = random_baseline()
    fig, ax = plt.subplots(figsize=(7, 2.5), layout="constrained")
    ax.hist(scores, bins=14, color=COLORS[0], edgecolor="white")
    ax.set(
        title=f"Random policy  /  100 episodes  /  mean {scores.mean():.1f}",
        xlabel="Return",
        ylabel="Episodes",
    )
    save(fig, "random")
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.4), layout="constrained")
    for (a, name), color in zip(AGENTS.items(), COLORS):
        path = ROOT / f"{a}23"
        h = pd.read_csv(path / "episodes.csv")
        v = pd.read_csv(path / "validation.csv")
        for ax, x, y, title in zip(
            axes.flat,
            [h.step, h.step, v.step, h.step],
            [
                h.reward,
                h.reward.rolling(20).mean(),
                v.validation,
                h.loss.rolling(10).mean(),
            ],
            [
                "Training return",
                "20-episode mean",
                "Validation return",
                "Huber loss / 10 episodes",
            ],
        ):
            ax.plot(
                x / 1000,
                y,
                color=color,
                lw=1 if ax is axes[0, 0] else 1.6,
                alpha=0.7 if ax is axes[0, 0] else 1,
                label=a,
            )
            ax.set(title=title, xlabel="Environment steps (thousands)")
            ax.grid(axis="y", alpha=0.18)
    axes[1, 0].axhline(475, color="grey", ls="--", lw=1)
    axes[0, 1].legend(ncol=4, fontsize=8)
    save(fig, "curves")
    save(policy(load(ROOT / "D23/model.pt")), "policy")
    fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    for i, (a, color) in enumerate(zip(AGENTS, COLORS)):
        m = main[main.agent == a].sort_values("seed")["mean"]
        ax.barh(i, m.mean(), color=color, height=0.54)
        ax.scatter(m, [i] * 3, c="#13233A", s=32, edgecolor="white", zorder=4)
    ax.set(
        yticks=range(4),
        yticklabels=list(AGENTS.values()),
        xlabel="Held-out return  /  dots represent training seeds",
        xlim=(0, 515),
    )
    ax.invert_yaxis()
    save(fig, "comparison")
    return main, sweep, scores


def report():
    main, sweep, scores = figures()
    c = canvas.Canvas("docs/MindPole_Report.pdf", pagesize=(595, 842))
    c.setTitle("MindPole | Computational Cognitive Science")

    def text(x, y, s, size=11, bold=False, color="#172F49"):
        c.setFillColor(color)
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawString(x, 842 - y, s)

    def page(n, title, sub):
        if n > 1:
            c.showPage()
        text(
            40,
            42,
            "MINDPOLE    /    COMPUTATIONAL COGNITIVE SCIENCE                                      FALL 2026",
            10,
            True,
            "#00766B",
        )
        text(40, 91, title, 25, True)
        text(40, 117, sub, 11, False, "#475F75")
        c.setStrokeColor("#B5D1D6")
        c.line(40, 710, 555, 710)
        c.line(40, 54, 555, 54)
        text(40, 811, "CARTPOLE-V1      /      RESEARCH REPORT", 9, True)
        text(515, 811, f"0{n} / 05", 9, True)

    def para(y, s):
        for line in simpleSplit(s, "Helvetica", 11, 510):
            text(40, y, line)
            y += 16
        return y

    def heading(y, s):
        text(40, y, s, 14, True, "#00766B")

    def pic(y, name, w, h):
        c.drawImage(
            str(ROOT / (name + ".png")),
            (595 - w) / 2,
            842 - y - h,
            w,
            h,
            preserveAspectRatio=True,
        )

    def table(y, rows, offsets):
        for i, row in enumerate(rows):
            c.setFillColor("#18324E" if not i else "#EDF5F5" if i % 2 else "#F6F9FB")
            c.rect(40, 842 - y - 7, 515, 24, fill=1, stroke=0)
            for x, val in zip(offsets, row):
                text(49 + x, y, str(val), 10, not i, "white" if not i else "#17334D")
            y += 24

    page(
        1,
        "Can curiosity improve balance?",
        "A four-way test of intrinsic reward and selective memory in a deep Q-network.",
    )
    heading(164, "The problem")
    para(
        186,
        "An agent observes cart position, cart velocity, pole angle and angular velocity. Each step it pushes left or right and earns one point. Crossing the position or angle boundary ends the episode. The time limit caps the return at 500. We ask whether prediction-based curiosity and selective replay improve performance under the same interaction budget.",
    )
    pic(253, "comparison", 497, 174)
    table(
        460,
        [["Agent", "Mean", "Seed SD", "500 / 90", "Mean loss", "First 475*"]]
        + [
            [
                a + "  " + AGENTS[a],
                f'{g["mean"].mean():.1f}',
                f'{g["mean"].std():.1f}',
                round(g.success.sum() * 30),
                f"{g.loss.mean():.3f}",
                str(int(g.first475.min())) if g.first475.notna().any() else "None",
            ]
            for a, g in main.groupby("agent")
        ],
        [0, 125, 185, 260, 335, 425],
    )
    para(
        600,
        "* Earliest validation mean of 475 across the three runs. Only one seed per enhanced agent reached it. Seed SD is the sample standard deviation of the three test means. Loss averages episode means and depends on replay weighting.",
    )
    heading(686, "What the comparison tells us")
    para(
        708,
        "Curiosity alone led on mean return. Combining both extensions gained 63.7 points over baseline, yet underperformed each extension alone. The small baseline seed spread and large variation in the other groups argue against claiming more reliable learning.",
    )
    page(
        2,
        "How the agent learns",
        "A common training loop isolates the two experimental changes.",
    )
    heading(165, "01    Value learning")
    para(
        187,
        "Two hidden layers of 128 ReLU units map four inputs to two action values. The behavior policy chooses a random push with probability epsilon and otherwise takes the larger value. Epsilon falls linearly from 1 to 0.02 by step 16,170 and remains there. Evaluation is greedy.",
    )
    text(
        53,
        266,
        "TD error = r + 0.99 (1 - terminal) max Q_target(next state, action) - Q(state, action)",
        11,
        True,
    )
    para(
        294,
        "After 256 interactions, Adam updates the online network every second step with batches of 64, learning rate 0.001, Huber loss and gradient norm clipped to 1. Target weights are copied every 250 steps. Timeouts stop collection but still allow bootstrapping. Huber loss limits the influence of large errors compared with the example squared loss.",
    )
    heading(389, "02    Curiosity and replay")
    para(
        411,
        "B and D train a 64-unit forward model to predict the state change from the current state and signed action. Before updating, we store the external reward plus 0.1 times min(1, 100 times the mean squared prediction error). The cap bounds the incentive to seek surprises. Testing uses only external return.",
    )
    para(
        499,
        "A and B draw uniformly from a circular buffer of 10,000 records. C and D sample with replacement in proportion to (absolute TD error + 0.00001) raised to 0.6. Importance weights use (N times probability) raised to minus beta, normalized by the batch maximum. Beta rises from 0.4 to 1. New items start at the largest priority seen.",
    )
    heading(606, "03    Evaluation protocol")
    para(
        628,
        "Each condition uses training seeds 7, 23 and 41 and 30,000 steps per seed. Training resets start at seed times 10,000. Every 2,000 steps the greedy policy uses resets 700000 through 700004. We retain the earliest maximum validation checkpoint, then test it on resets 900000 through 900029. Resets are paired across agents. The 90 scores per condition share three fitted models.",
    )
    para(
        741,
        "Success means exactly 500 steps. First passage to 475 is a validation diagnostic. A missing passage remains missing. Neither measure establishes sustained convergence.",
    )
    page(
        3,
        "Learning varies across runs",
        "Training seed 23 illustrates the trajectory. Page 1 aggregates all three seeds.",
    )
    pic(146, "curves", 520, 281)
    heading(456, "Exploration and stability")
    para(
        478,
        "Training includes random pushes, so its returns can lag greedy validation. The validation spikes also disappear at later checkpoints, even after exploration has fallen. B and C first reach 475 at 8,000 and 6,000 steps on this seed. D takes 30,000. Prioritized replay changes the loss weights, so a lower plotted loss need not indicate a better policy.",
    )
    pic(552, "policy", 388, 177)
    para(
        747,
        "The D23 policy slice fixes both velocities at zero. A change in color marks a switch in the preferred push. Real trajectories use all four inputs, including angular velocity.",
    )
    page(
        4,
        "Which settings mattered?",
        "One factor at a time  /  baseline DQN  /  seed 7  /  30,000 interactions per run",
    )
    table(
        170,
        [["Run", "Hidden units", "Rate", "Capacity", "Best val.", "Test mean"]]
        + [
            [
                r.run,
                r.widths,
                f"{r.lr:g}",
                r.capacity,
                f"{r.best_val:.1f}",
                f"{r.mean:.1f}",
            ]
            for r in sweep.itertuples()
        ],
        [0, 84, 192, 261, 345, 425],
    )
    heading(438, "Capacity and learning rate")
    para(
        460,
        "At this seed, the reference rate gave 245.1 points. A tenfold decrease gave 189.0 and a tenfold increase gave 241.1. Reducing capacity to 1,000 improved the test mean to 452.4. The 50,000-slot run selected step 2,000, before either larger buffer had filled, so its agreement with the reference does not establish equal long-run behavior.",
    )
    heading(560, "Network shape")
    para(
        582,
        "Two 256-unit layers beat two 64-unit layers. A single 512-unit layer scored 500 on every test reset, while three shrinking layers scored 170.2. Parameter counts differ. Replicate across more training seeds before choosing a default. This exploratory sweep uses the same test resets, so a future tuned model needs a fresh evaluation set.",
    )
    heading(687, "Random control")
    para(
        709,
        f"A uniformly random policy averaged {scores.mean():.2f} points over 100 episodes. Even the weakest tested architecture exceeded this reference. The notebook includes the full histogram and empirical state ranges.",
    )
    page(
        5,
        "Cognitive interpretation",
        "The measurements describe algorithmic behavior. Biological parallels are hypotheses.",
    )
    for y, title, body in [
        (
            165,
            "Prediction and reward",
            "The signed TD error tracks surprise about future return, analogous to reward prediction signals studied in dopamine neurons. The curiosity model measures a different surprise, the unsigned error in predicting physical state. Predictable transitions may still have large TD errors.",
        ),
        (
            277,
            "Selective recall and curiosity",
            "Replay reuses past experience, a computational analogy to memory consolidation and hippocampal replay. Priorities favor unexpected value updates. A novelty bonus can encourage exploration, but noisy or difficult transitions may stay surprising even when they are unhelpful.",
        ),
        (
            389,
            "Attention and self-monitoring",
            "We measure local sensitivity of the right-minus-left Q gap with absolute gradients scaled by perturbations of 0.1 m, 0.1 m/s, 0.01 rad and 0.1 rad/s. The normalized shares depend on those scales. Uncertainty is exp(-absolute gap). A narrow margin flags a close decision. These readouts neither steer the controller nor estimate calibrated success probabilities.",
        ),
        (
            515,
            "Habit, value and planning",
            "Action values invite a comparison with expected-value coding in orbitofrontal cortex. DQN acts from learned values, akin to habitual responding. Its auxiliary predictor supplies a bonus without planning future action sequences. A model-based extension could compare imagined trajectories.",
        ),
        (
            624,
            "Conclusion and next experiment",
            "Curiosity had the strongest average in this sample. The combination did not consistently win. Repeat with more training seeds, matched parameter counts and a separate final test set. Compare clipped bonuses with normalized prediction errors and record wall-clock cost.",
        ),
    ]:
        heading(y, title)
        para(y + 22, body)
    text(
        40,
        738,
        "Course brief: The Curious CartPole, Prof. Alaa E. Abdel-Hakim, Fall 2026.",
        10,
    )
    link = "https://github.com/atefmohamed8687/MindPole"
    text(40, 761, link, 11, True, "#00766B")
    c.linkURL(link, (40, 77, 330, 96))
    c.save()


if __name__ == "__main__":
    report()
