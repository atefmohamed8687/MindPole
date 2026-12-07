from pathlib import Path
import numpy as np
import torch
import pytest
from task01_environment.environment import make_env
from task02_dqn.dqn import DQN, bellman, load
from task03_memory.memory import ReplayBuffer
from task04_curiosity.curiosity import Curiosity
from task05_cognition.cognition import analyze_attention, estimate_uncertainty
from task06_training.training import train, evaluate_agent


def test_env():
    env = make_env()
    s, _ = env.reset(seed=0)
    assert (
        s.shape == (4,)
        and env.action_space.n == 2
        and env.spec.max_episode_steps == 500
    )
    assert len(env.step(0)) == 5
    env.close()


def test_value():
    net = DQN()
    for p in net.parameters():
        p.data.zero_()
    net[-1].bias.data[1] = 2.0
    assert net.select_action(np.zeros(4)) == 1
    y = bellman(net, torch.zeros(2, 4), torch.ones(2), torch.tensor([1.0, 0.0]))
    assert torch.allclose(y, torch.tensor([1.0, 2.98])) and not y.requires_grad


def test_memory():
    m = ReplayBuffer(3, True, 2)
    for i in range(4):
        m.store(np.full(4, i), 0, 1, np.zeros(4), False)
    assert len(m) == 3 and m.x[0, 0] == 3
    m.refresh(np.arange(3), np.array([100.0, 0.1, -0.1]))
    idx, _, w = m.sample(1000, 0.7)
    assert (idx == 0).mean() > 0.9 and 0 < w.min() <= w.max() <= 1


def test_curiosity():
    model = Curiosity()
    s = np.zeros(4, dtype=np.float32)
    pred = model(torch.tensor(s)[None], torch.tensor([1.0])).detach().numpy()[0]
    assert model.compute_intrinsic_reward(s, 1, pred) == (0.0, 0.0)
    assert model.compute_intrinsic_reward(s, 1, pred + 2)[1] == 1.0


def test_monitoring():
    net = DQN()
    att, gap = analyze_attention(net, np.ones(4))
    assert np.isclose(att.sum(), 1) and estimate_uncertainty(0) == 1
    assert all(p.grad is None for p in net.parameters())


@pytest.mark.parametrize("agent", list("ABCD"))
def test_pipeline(tmp_path, agent):
    row = train(agent, 7, 500, folder=tmp_path)
    net = load(tmp_path / f"{agent}7" / "model.pt")
    assert row["mean"] == evaluate_agent(net).mean()
    assert np.isfinite(row["loss"])


def test_dashboard():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "task07_dashboard/dashboard.py"),
        default_timeout=30,
    ).run()
    assert not app.exception
    app.button[2].click().run()
    assert app.session_state["count"] == 1
    app.button[3].click().run()
    assert app.session_state["count"] == 0
    for page in app.radio[0].options[1:]:
        app.radio[0].set_value(page).run()
        assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    app.select_slider[0].set_value(500).run()
    app.button[1].click().run()
    assert not app.exception and "trial_result" in app.session_state
