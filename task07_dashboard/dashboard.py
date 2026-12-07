"""Run with python -m streamlit run task07_dashboard/dashboard.py."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
import streamlit as st
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
# Allow Streamlit Cloud to import sibling task packages from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from task01_environment.environment import FEATURES, make_env
from task02_dqn.dqn import load
from task05_cognition.cognition import analyze_attention, estimate_uncertainty
from task06_training.training import train, evaluate_agent, AGENTS, SEEDS

ROOT = Path(__file__).resolve().parents[1] / "results"
COLORS = ["#2766BD", "#E07837", "#8259B8", "#008875"]


def policy(net):
    x, y = np.meshgrid(np.linspace(-2.4, 2.4, 121), np.linspace(-0.21, 0.21, 81))
    grid = np.stack([x, x * 0, y, x * 0], axis=-1)
    with torch.no_grad():
        z = net(torch.FloatTensor(grid)).argmax(-1).numpy()
    fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    im = ax.imshow(
        z,
        extent=(-2.4, 2.4, -0.21, 0.21),
        aspect="auto",
        origin="lower",
        cmap=ListedColormap([COLORS[0], COLORS[1]]),
        vmin=-0.5,
        vmax=1.5,
    )
    fig.colorbar(im, ax=ax, ticks=[0, 1]).ax.set_yticklabels(["Left", "Right"])
    ax.set(
        xlabel="Cart position (m)",
        ylabel="Pole angle (rad)",
        title="Greedy policy  /  both velocities fixed at zero",
    )
    return fig


def summary():
    return pd.concat(
        [pd.read_csv(ROOT / f"{a}{s}" / "summary.csv") for a in AGENTS for s in SEEDS],
        ignore_index=True,
    )


def main():
    st.set_page_config(
        page_title="MindPole • Balance lab", page_icon="⚖️", layout="wide"
    )
    torch.set_num_threads(1)
    st.sidebar.title("MindPole")
    st.sidebar.caption("COMPUTATIONAL COGNITIVE SCIENCE  /  2026")
    agent = st.sidebar.selectbox(
        "Controller",
        list(AGENTS),
        index=3,
        format_func=lambda a: f"{a}  ·  {AGENTS[a]}",
    )
    seed = st.sidebar.selectbox("Training seed", SEEDS, index=1)
    page = st.sidebar.radio(
        "Workspace",
        [
            "Live simulation",
            "Learning curves",
            "Memory",
            "Curiosity",
            "Attention & monitoring",
            "Experiments",
            "Train & evaluate",
        ],
    )
    path = ROOT / f"{agent}{seed}"
    net = load(path / "model.pt")
    h = pd.read_csv(path / "episodes.csv").set_index("episode")
    row = pd.read_csv(path / "summary.csv").iloc[0]
    st.caption(f"CARTPOLE–V1   /   {AGENTS[agent].upper()}   /   SEED {seed}")
    st.title(page)
    c = st.columns(4)
    for col, label, val in zip(
        c,
        ["Mean test return", "500-step finishes", "Test SD", "Selected step"],
        [
            f'{row["mean"]:.1f}',
            f"{row.success:.1%}",
            f"{row.sd:.1f}",
            f"{row.selected:,.0f}",
        ],
    ):
        col.metric(label, val)
    st.caption(
        "Selected by 5 validation episodes. Metrics above use 30 separate test episodes."
    )
    st.divider()
    if page == "Live simulation":
        ss = st.session_state
        trial = st.number_input("Simulation seed", 0, 999999, 600000)

        def reset():
            if "env" in ss:
                ss.env.close()
            ss.env = make_env("rgb_array")
            ss.obs, _ = ss.env.reset(seed=trial)
            ss.key_run = (agent, seed, trial)
            ss.running = False
            ss.done = False
            ss.count = 0
            ss.trace = []

        if ss.get("key_run") != (agent, seed, trial):
            reset()
        a, b, c, d = st.columns(4)
        if d.button("Reset"):
            reset()
        if a.button("Start", type="primary"):
            if ss.done:
                reset()
            ss.running = True
        if b.button("Pause"):
            ss.running = False
        single = c.button("Step")

        @st.fragment(run_every=0.12 if ss.running else None)
        def live():
            if (ss.running or single) and not ss.done:
                for _ in range(4 if ss.running else 1):
                    att, gap = analyze_attention(net, ss.obs)
                    action = net.select_action(ss.obs)
                    ss.trace.append(
                        [*ss.obs, action, gap, estimate_uncertainty(gap), *att]
                    )
                    ss.obs, _, end, limit, _ = ss.env.step(action)
                    ss.count += 1
                    if end or limit:
                        ss.done = True
                        ss.running = False
                        st.rerun()
            left, right = st.columns([3, 2])
            left.image(ss.env.render(), use_container_width=True)
            right.subheader(f"{ss.count} / 500 steps")
            if ss.done:
                right.info("Time limit" if ss.count == 500 else "Balance lost")
            else:
                right.write(
                    "Next push  "
                    + ("← Left" if net.select_action(ss.obs) == 0 else "Right →")
                )
            att, gap = analyze_attention(net, ss.obs)
            right.caption(
                f"Margin confidence {1-estimate_uncertainty(gap):.2f}  ·  Local sensitivity"
            )
            for feature, value, share in zip(FEATURES, ss.obs, att):
                right.progress(
                    float(share), text=f"{feature}   {value:+.3f}   ·   {share:.0%}"
                )
            if ss.trace and not ss.running:
                df = pd.DataFrame(
                    ss.trace,
                    columns=FEATURES
                    + [
                        "action",
                        "gap",
                        "uncertainty",
                        "x share",
                        "v share",
                        "angle share",
                        "omega share",
                    ],
                )
                st.write("Closest decisions in this episode")
                st.dataframe(df.nlargest(5, "uncertainty"))

        live()
    elif page == "Learning curves":
        left, right = st.columns(2)
        left.write("External return and 20-episode mean")
        left.line_chart(h.reward.to_frame().assign(rolling=h.reward.rolling(20).mean()))
        right.write("Greedy validation by training step")
        right.line_chart(
            pd.read_csv(path / "validation.csv").set_index("step").validation
        )
        left.write("Mean training loss per episode")
        left.line_chart(h.loss)
        right.write("Exploration probability")
        right.line_chart(h.epsilon)
        st.pyplot(policy(net))
    elif page == "Memory":
        memory = pd.read_csv(path / "memory.csv")
        st.subheader(f"{row.stored:,} transitions at training end")
        st.caption(
            "30 updated records sorted by priority. Uniform replay assigns the same priority to every record. TD is the last signed error."
        )
        st.dataframe(memory)
        slot = st.selectbox("Inspect slot", memory.slot.astype(int))
        st.json(memory[memory.slot == slot].iloc[0].to_dict())
    elif page == "Curiosity":
        if agent in "AC":
            st.info(
                "Forward prediction is disabled for this control. Select B or D to see prediction errors."
            )
        st.write("Mean next-state prediction error")
        st.line_chart(h.prediction_error)
        st.write("External return and weighted intrinsic bonus")
        st.line_chart(h[["reward", "bonus"]])
        st.line_chart(h.bonus)
    elif page == "Attention & monitoring":
        st.write("Sensitivity shares at episode end · 10-episode means")
        st.line_chart(
            h[["position", "velocity", "angle", "rotation"]].rolling(10).mean()
        )
        st.caption(
            "Absolute gradients of the Q gap scaled by [0.1 m, 0.1 m/s, 0.01 rad, 0.1 rad/s]. These observations can be terminal."
        )
        st.write("Rolling return standard deviation")
        st.line_chart(h.reward_sd20)
        st.write("Highest uncertainty at episode end")
        st.dataframe(h.nlargest(10, "uncertainty"))
        st.caption(
            "Uncertainty = exp(−|Q right − Q left|). Margin confidence = 1 − uncertainty. Neither is a probability of success."
        )
    elif page == "Experiments":
        df = summary()
        st.write("Average test return by agent • 3 training seeds")
        st.bar_chart(df.groupby("agent")["mean"].mean())
        st.dataframe(df)
        st.caption(
            "first475 is the first validation check averaging at least 475. Missing means never reached."
        )
        st.write("One-factor experiments • seed 7")
        st.dataframe(pd.read_csv(ROOT / "sweep.csv"))
        st.video(str(ROOT / "demo.mp4"))
    else:
        if st.button("Evaluate saved policy on 10 new resets"):
            scores = evaluate_agent(net, 650000, 10)
            st.write(f"Mean {scores.mean():.1f}", scores.tolist())
        budget = st.select_slider(
            "New training budget (steps)", [500, 2000, 10000, 30000], value=2000
        )
        st.caption("This isolated run leaves the published experiments unchanged.")
        if st.button("Train from scratch"):
            bar = st.progress(0.0)
            with TemporaryDirectory() as tmp:
                result = train(
                    agent,
                    seed,
                    budget,
                    folder=tmp,
                    progress=lambda t, n, v: bar.progress(
                        t / n, text=f"{t} steps · validation {v:.1f}"
                    ),
                )
                st.session_state.trial_result = (
                    result,
                    (Path(tmp) / f"{agent}{seed}" / "model.pt").read_bytes(),
                )
        if "trial_result" in st.session_state:
            result, data = st.session_state.trial_result
            st.write("Last local run", result)
            st.download_button("Save trained model", data, "trial.pt")


if __name__ == "__main__":
    main()
