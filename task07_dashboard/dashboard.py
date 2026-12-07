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



@st.cache_data(max_entries=64, show_spinner=False)
def simulation_trace(model_path, model_revision, trial):
    """Generate a real greedy-policy episode once; play it locally in the browser."""
    net = load(model_path)
    env = make_env()
    frames = []
    try:
        obs, _ = env.reset(seed=trial)
        for step in range(501):
            att, gap = analyze_attention(net, obs)
            action = net.select_action(obs)
            frames.append(dict(obs=obs.tolist(), attention=att.tolist(),
                               action=int(action), gap=float(gap),
                               uncertainty=estimate_uncertainty(gap)))
            if step == 500:
                break
            obs, _, end, limit, _ = env.step(action)
            if end or limit:
                att, gap = analyze_attention(net, obs)
                frames.append(dict(obs=obs.tolist(), attention=att.tolist(),
                                   action=int(net.select_action(obs)), gap=float(gap),
                                   uncertainty=estimate_uncertainty(gap)))
                break
    finally:
        env.close()
    return frames


def simulation_player(frames):
    import json
    from streamlit.components.v1 import html
    template = """<!doctype html>
<html><head><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{color-scheme:light dark} *{box-sizing:border-box}
body{margin:0;font:14px system-ui,sans-serif;color:CanvasText;background:Canvas}
.controls{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin:4px 0 14px}
button,select{font:inherit;border:1px solid #8888;border-radius:8px;padding:8px 14px;background:Canvas;color:CanvasText;cursor:pointer}
button:first-child{background:#2766bd;color:white;border-color:#2766bd}
.layout{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:18px}
canvas{width:100%;height:auto;display:block;border:1px solid #8885;border-radius:10px;background:#f1f5f9}
h2{font-size:21px;margin:0 0 8px} .muted{opacity:.7;font-size:12px}
.meter{margin:10px 0}.track{height:7px;border-radius:6px;background:#8884;overflow:hidden}
.fill{height:100%;background:#008875;border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:12px;font-variant-numeric:tabular-nums}
td,th{padding:6px;text-align:right;border-bottom:1px solid #8884;white-space:nowrap}
#details{margin-top:12px;overflow-x:auto} @media(max-width:650px){.layout{grid-template-columns:1fr}}
</style></head><body>
<div class="controls">
<button id="start">Start</button><button id="pause">Pause</button>
<button id="step">Step</button><button id="reset">Reset</button>
<label>Speed <select id="speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label>
</div>
<div class="layout"><div><canvas id="scene" width="800" height="410" aria-label="CartPole simulation"></canvas>
<p class="muted">Actual saved DQN policy and Gymnasium episode; smooth playback rendered in your browser. 1× = 50 environment steps/s.</p></div>
<div><h2 id="count"></h2><div id="status"></div><p id="confidence" class="muted"></p><div id="meters"></div></div></div>
<div id="details"></div>
<script>
const frames=__FRAMES__, names=__FEATURES__;
const $=id=>document.getElementById(id), canvas=$("scene"), ctx=canvas.getContext("2d");
const meters=names.map(name=>{const el=document.createElement("div");el.className="meter";
 const label=document.createElement("div"), track=document.createElement("div"), fill=document.createElement("div");
 track.className="track";fill.className="fill";track.append(fill);el.append(label,track);$("meters").append(el);return {name,label,fill};});
const last=frames.length-1;let cursor=0,running=false,raf=0,previous=0,shown=-1;
function draw(){
 const i=Math.floor(cursor), a=frames[i], b=frames[Math.min(i+1,last)], t=cursor-i;
 const x=a.obs[0]+(b.obs[0]-a.obs[0])*t, angle=a.obs[2]+(b.obs[2]-a.obs[2])*t;
 const cx=400+x*(800/4.8), cy=320;
 ctx.clearRect(0,0,800,410);ctx.strokeStyle="#64748b";ctx.lineWidth=3;
 ctx.beginPath();ctx.moveTo(0,351);ctx.lineTo(800,351);ctx.stroke();
 ctx.strokeStyle="#94a3b8";ctx.setLineDash([7,7]);ctx.beginPath();ctx.moveTo(400,90);ctx.lineTo(400,350);ctx.stroke();ctx.setLineDash([]);
 ctx.fillStyle="#253349";ctx.fillRect(cx-40,cy-20,80,40);
 ctx.fillStyle="#334155";for(const dx of [-25,25]){ctx.beginPath();ctx.arc(cx+dx,cy+24,10,0,Math.PI*2);ctx.fill();}
 ctx.strokeStyle="#d97706";ctx.lineWidth=15;ctx.lineCap="round";ctx.beginPath();ctx.moveTo(cx,cy-9);
 ctx.lineTo(cx+Math.sin(angle)*166.67,cy-9-Math.cos(angle)*166.67);ctx.stroke();
 ctx.fillStyle="#2563eb";ctx.beginPath();ctx.arc(cx,cy-9,9,0,Math.PI*2);ctx.fill();ctx.lineCap="butt";
 if(shown!==i){shown=i;$("count").textContent=i+" / 500 steps";
 $("status").textContent=i===last?(last===500?"Time limit":"Balance lost"):"Next push  "+(a.action===0?"← Left":"Right →");
 $("confidence").textContent="Margin confidence "+(1-a.uncertainty).toFixed(2)+" · Local sensitivity";
 meters.forEach((m,k)=>{m.label.textContent=m.name+"  "+a.obs[k].toFixed(3)+"  ·  "+Math.round(a.attention[k]*100)+"%";m.fill.style.width=Math.max(0,Math.min(100,a.attention[k]*100))+"%";});}
}
function details(){
 const rows=frames.slice(0,Math.floor(cursor)).map((f,i)=>({f,i})).sort((a,b)=>b.f.uncertainty-a.f.uncertainty).slice(0,5);
 const box=$("details");box.replaceChildren();if(!rows.length)return;
 const heading=document.createElement("strong");heading.textContent="Closest decisions in this episode";box.append(heading);
 const table=document.createElement("table"), header=table.insertRow();
 ["Step",...names,"Action","Q gap","Uncertainty","x share","v share","angle share","omega share"].forEach(v=>{const th=document.createElement("th");th.textContent=v;header.append(th);});
 rows.forEach(({f,i})=>{const row=table.insertRow();[i,...f.obs.map(v=>v.toFixed(3)),f.action===0?"Left":"Right",f.gap.toFixed(3),f.uncertainty.toFixed(3),...f.attention.map(v=>Math.round(v*100)+"%")].forEach(v=>{row.insertCell().textContent=v;});});box.append(table);
}
function pause(){running=false;cancelAnimationFrame(raf);cursor=Math.floor(cursor);draw();details();}
function tick(now){if(!running)return;
 if(previous)cursor=Math.min(last,cursor+Math.min(now-previous,100)*0.05*Number($("speed").value));
 previous=now;draw();if(cursor>=last){pause();return;}raf=requestAnimationFrame(tick);}
$("start").onclick=()=>{if(running)return;if(cursor>=last){cursor=0;shown=-1;}running=true;previous=0;$("details").replaceChildren();raf=requestAnimationFrame(tick);};
$("pause").onclick=pause;
$("step").onclick=()=>{pause();cursor=Math.min(last,cursor+1);draw();details();};
$("reset").onclick=()=>{pause();cursor=0;shown=-1;draw();$("details").replaceChildren();};
draw();
</script></body></html>"""
    payload = template.replace("__FRAMES__", json.dumps(frames, allow_nan=False, separators=(",", ":")))
    payload = payload.replace("__FEATURES__", json.dumps(FEATURES))
    html(payload, height=780, scrolling=True)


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
        trial = st.number_input("Simulation seed", 0, 999999, 600000)
        model_path = path / "model.pt"
        with st.spinner("Preparing policy episode..."):
            frames = simulation_trace(str(model_path), model_path.stat().st_mtime_ns, int(trial))
        simulation_player(frames)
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
