"""Fixed interaction budgets, disjoint resets, periodic greedy validation and held-out tests."""

from pathlib import Path
import copy
import numpy as np
import torch
import pandas as pd
from task01_environment.environment import make_env
from task02_dqn.dqn import DQN, update, load
from task03_memory.memory import ReplayBuffer
from task04_curiosity.curiosity import Curiosity
from task05_cognition.cognition import analyze_attention, estimate_uncertainty

AGENTS = dict(A="Baseline", B="Curious", C="Prioritized", D="MindPole")
SEEDS = (7, 23, 41)


def evaluate_agent(net, first=900000, count=30):
    env = make_env()
    scores = []
    for seed in range(first, first + count):
        s, _ = env.reset(seed=seed)
        total = 0
        while True:
            s, r, end, limit, _ = env.step(net.select_action(s))
            total += r
            if end or limit:
                break
        scores.append(total)
    env.close()
    return np.array(scores)


def train(
    agent="D",
    seed=7,
    steps=30000,
    widths=(128, 128),
    lr=0.001,
    capacity=10000,
    folder="results",
    tag=None,
    progress=None,
):
    assert agent in AGENTS and steps >= 500 and capacity >= 64
    out = Path(folder) / (tag or f"{agent}{seed}")
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = DQN(widths)
    target = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    replay = ReplayBuffer(capacity, agent in "CD", seed + 1)
    curiosity = Curiosity() if agent in "BD" else None
    env = make_env()
    ep = 0
    s, _ = env.reset(seed=seed * 10000)
    best = -1
    reached = None
    history = []
    checks = []
    rewards = []
    losses = []
    errors = []
    bonuses = []
    total = 0
    for t in range(1, steps + 1):
        eps = max(0.02, 1 - t / (steps * 0.55))
        a = net.select_action(s, eps, rng)
        ns, r, end, limit, _ = env.step(a)
        err, bonus = (
            curiosity.compute_intrinsic_reward(s, a, ns) if curiosity else (0.0, 0.0)
        )
        replay.store(s, a, r + 0.1 * bonus, ns, end)
        errors.append(err)
        bonuses.append(0.1 * bonus)
        total += r
        if t >= 256 and t % 2 == 0:
            idx, batch, w = replay.sample(64, 0.4 + 0.6 * t / steps)
            loss, td = update(net, target, opt, batch, w)
            replay.refresh(idx, td)
            losses.append(loss)
            if curiosity:
                curiosity.learn(batch)
        if t % 250 == 0:
            target.load_state_dict(net.state_dict())
        s = ns
        if end or limit:
            ep += 1
            rewards.append(total)
            att, gap = analyze_attention(net, s)
            history.append(
                [
                    ep,
                    t,
                    total,
                    eps,
                    np.mean(losses) if losses else None,
                    np.mean(errors),
                    sum(bonuses),
                    np.std(rewards[-20:]),
                    estimate_uncertainty(gap),
                    *att,
                ]
            )
            s, _ = env.reset(seed=seed * 10000 + ep)
            losses, errors, bonuses = [], [], []
            total = 0
        if t % 2000 == 0 or t == steps:
            val = evaluate_agent(net, 700000, 5).mean()
            checks.append([t, ep, val])
            if val >= 475 and reached is None:
                reached = t
            if val > best:
                best = val
                chosen = t
                torch.save(
                    dict(
                        widths=widths,
                        weights=net.state_dict(),
                        step=t,
                        agent=agent,
                        seed=seed,
                    ),
                    out / "model.pt",
                )
            if progress:
                progress(t, steps, val)
    env.close()
    hist = pd.DataFrame(
        history,
        columns="episode step reward epsilon loss prediction_error bonus reward_sd20 uncertainty position velocity angle rotation".split(),
    )
    hist.to_csv(out / "episodes.csv", index=False, float_format="%.7g")
    pd.DataFrame(checks, columns=["step", "episode", "validation"]).to_csv(
        out / "validation.csv", index=False
    )
    pd.DataFrame(
        replay.snapshot(),
        columns="slot x v angle omega action combined_reward next_x next_v next_angle next_omega terminal td priority".split(),
    ).to_csv(out / "memory.csv", index=False)
    scores = evaluate_agent(load(out / "model.pt"))
    np.savetxt(out / "test.csv", scores, fmt="%d", header="reward", comments="")
    row = dict(
        agent=agent,
        seed=seed,
        steps=steps,
        widths="-".join(map(str, widths)),
        lr=lr,
        capacity=capacity,
        best_val=best,
        selected=chosen,
        first475=reached,
        mean=scores.mean(),
        sd=scores.std(),
        success=(scores == 500).mean(),
        loss=hist.loss.mean(),
        last20=np.mean(rewards[-20:]),
        stored=len(replay),
    )
    pd.DataFrame([row]).to_csv(out / "summary.csv", index=False)
    return row


def suite():
    for agent in "ADBC":
        for seed in SEEDS:
            yield dict(agent=agent, seed=seed)
    for name, params in [
        ("lr_high", dict(lr=0.01)),
        ("lr_low", dict(lr=0.0001)),
        ("h64", dict(widths=(64, 64))),
        ("h256", dict(widths=(256, 256))),
        ("small", dict(capacity=1000)),
        ("large", dict(capacity=50000)),
        ("deep", dict(widths=(256, 128, 64))),
        ("wide", dict(widths=(512,))),
    ]:
        yield dict(agent="A", seed=7, tag=name, **params)


def run(config):
    result = train(**config)
    print(config, result, flush=True)


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--folder", default="runs")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run, [dict(**c, folder=args.folder) for c in suite()]))
