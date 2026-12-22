"""Safety checks. Run with: python test_experiment.py"""
import csv, tempfile
from pathlib import Path

import numpy as np
from experiment import CONFIG, METHODS, Network, run

SMALL = {**CONFIG, "n_tasks": 6}


def scores(method, out):
    run((method, 0, SMALL, out))
    with open(Path(out) / "logs" / method / "seed_0" / "metrics.csv") as f:
        return [{k: v for k, v in r.items() if k != "seconds"} for r in csv.DictReader(f)]


def test_repeatable():
    for m in METHODS:
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            assert scores(m, a) == scores(m, b), m


def test_learning_direction():
    """The hand-written gradient must match a direct numerical estimate."""
    rng = np.random.default_rng(0)
    net = Network({**CONFIG, "lr": 0.0}, rng)
    x, y = rng.normal(size=(32, 20)), rng.integers(10, size=32)

    def loss():
        o = net.forward(x)[2]
        o = o - o.max(1, keepdims=True)
        return -(o[np.arange(32), y] - np.log(np.exp(o).sum(1))).mean()
    net.learn(x, y)                       # lr=0: weights stay, m = 0.1 * gradient
    for p, m in zip(net.params, net.m):
        i = np.unravel_index(np.abs(m).argmax(), m.shape)
        old = p[i]
        p[i] = old + 1e-5; up = loss()
        p[i] = old - 1e-5; down = loss()
        p[i] = old
        assert abs((up - down) / 2e-5 - m[i] * 10) < 1e-5


def test_wake_up_restarts_only_sleeping_cells():
    net = Network(CONFIG, np.random.default_rng(0))
    x = np.random.default_rng(1).normal(size=(256, 20))
    net.b[0][3] = -1000                   # force one cell to sleep
    before = net.W[0].copy()
    assert net.dormant(x)[0][3]
    net.wake_up(x)
    assert not net.dormant(x)[0][3]
    changed = np.flatnonzero((net.W[0] != before).any(0))
    assert list(changed) == [3]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("PASS", name)
