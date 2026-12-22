"""Small plasticity experiment: can a neural network keep learning new tasks?

Every task uses the same input points but NEW random labels. All tasks are
equally hard, so if the score drops over time, the network has become worse
at learning. That is "loss of plasticity".

Run everything:      python experiment.py
Quick check (~1 min): python experiment.py --quick
"""
import argparse, csv, json, logging, platform, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CONFIG = dict(
    n_points=256,         # examples to learn in each task
    n_inputs=20,          # numbers describing each example
    n_classes=10,         # possible labels (random guessing = 10% correct)
    hidden=64,            # brain cells in each of the 2 hidden layers
    n_tasks=100,          # how many times the task changes
    steps_per_task=400,   # learning steps per task
    batch=32,             # examples seen in each step
    lr=0.003,             # learning speed (Adam optimiser)
    dormant_tau=0.025,    # a cell is "sleeping" if its activity <= 2.5% of layer average
    wake_every=250,       # wake_up: check for sleeping cells every N steps (not in line with task changes)
    refresh_rate=0.0005,  # refresh: fraction of cells restarted per step
    refresh_min_age=400,  # refresh: do not restart cells younger than this
    restart_every=2130,   # partial_restart: restart last layers every N steps (not in line with task changes)
)
METHODS = ["no_fix", "frozen", "refresh", "wake_up", "partial_restart"]


class Network:
    """Input -> 64 cells -> 64 cells -> 10 outputs, ReLU cells, Adam optimiser."""

    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.sizes = [cfg["n_inputs"], cfg["hidden"], cfg["hidden"], cfg["n_classes"]]
        self.W = [self.fresh_weights(i) for i in range(3)]
        self.b = [np.zeros(n) for n in self.sizes[1:]]
        self.params = self.W + self.b
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0
        self.restarted = 0
        # used only by "refresh"
        self.utility = [np.zeros(cfg["hidden"]) for _ in range(2)]
        self.age = [np.zeros(cfg["hidden"]) for _ in range(2)]
        self.owed = [0.0, 0.0]

    def fresh_weights(self, layer):
        n_in, n_out = self.sizes[layer], self.sizes[layer + 1]
        return self.rng.normal(0, np.sqrt(2 / n_in), (n_in, n_out))

    def forward(self, x):
        h1 = np.maximum(0, x @ self.W[0] + self.b[0])
        h2 = np.maximum(0, h1 @ self.W[1] + self.b[1])
        return h1, h2, h2 @ self.W[2] + self.b[2]

    def learn(self, x, y):
        """One learning step. Returns the activity of both hidden layers."""
        h1, h2, out = self.forward(x)
        p = np.exp(out - out.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p[np.arange(len(y)), y] -= 1
        d3 = p / len(y)
        d2 = (d3 @ self.W[2].T) * (h2 > 0)
        d1 = (d2 @ self.W[1].T) * (h1 > 0)
        grads = [x.T @ d1, h1.T @ d2, h2.T @ d3, d1.sum(0), d2.sum(0), d3.sum(0)]
        self.t += 1
        for q, g, m, v in zip(self.params, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            q -= self.cfg["lr"] * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)
        return h1, h2

    def dormant(self, x):
        """Which cells are sleeping, for each hidden layer."""
        masks = []
        for h in self.forward(x)[:2]:
            activity = np.abs(h).mean(0)
            masks.append(activity <= self.cfg["dormant_tau"] * (activity.mean() + 1e-12))
        return masks

    def restart_cells(self, layer, cells):
        """Give chosen cells new incoming weights and zero outgoing weights."""
        if len(cells) == 0:
            return
        self.W[layer][:, cells] = self.fresh_weights(layer)[:, cells]
        self.b[layer][cells] = 0
        self.W[layer + 1][cells] = 0
        for memory in (self.m, self.v):
            memory[layer][:, cells] = 0
            memory[layer + 1][cells] = 0
            memory[3 + layer][cells] = 0
        self.restarted += len(cells)

    # ---- the three fixes ----
    def refresh(self, activities):
        """Simplified continual backpropagation (idea: Dohare et al., 2024)."""
        for layer, h in enumerate(activities):
            useful = np.abs(h).mean(0) * np.abs(self.W[layer + 1]).sum(1)
            self.utility[layer] += 0.01 * (useful - self.utility[layer])
            self.age[layer] += 1
            old = np.flatnonzero(self.age[layer] > self.cfg["refresh_min_age"])
            self.owed[layer] += self.cfg["refresh_rate"] * len(old)
            n = int(self.owed[layer])
            if n:
                self.owed[layer] -= n
                worst = old[np.argsort(self.utility[layer][old])[:n]]
                self.restart_cells(layer, worst)
                self.utility[layer][worst] = 0
                self.age[layer][worst] = 0

    def wake_up(self, x):
        """Restart only the sleeping cells (idea: ReDo, Sokar et al., 2023)."""
        for layer, mask in enumerate(self.dormant(x)):
            self.restart_cells(layer, np.flatnonzero(mask))

    def partial_restart(self):
        """Restart the last hidden layer and output layer (idea: Nikishin et al., 2022)."""
        for i in (1, 2):
            self.W[i][:] = self.fresh_weights(i)
            self.b[i][:] = 0
            for memory in (self.m, self.v):
                memory[i][:] = 0
                memory[3 + i][:] = 0
        self.restarted += self.cfg["hidden"]


def run(job):
    """One experiment = one method + one seed. Saves its own log folder."""
    method, seed, cfg, out = job
    folder = Path(out) / "logs" / method / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(
        dict(method=method, seed=seed, **cfg, python=platform.python_version(),
             numpy=np.__version__), indent=2))
    log = logging.getLogger(f"{method}-{seed}")
    log.setLevel(logging.INFO)
    log.propagate = False
    handler = logging.FileHandler(folder / "run.log", mode="w")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.handlers = [handler]
    log.info("START method=%s seed=%s", method, seed)

    # Separate random streams: every method sees the same data for a given seed.
    data_rng = np.random.default_rng([seed, 1])
    net = Network(cfg, np.random.default_rng([seed, 2]))
    x = data_rng.normal(size=(cfg["n_points"], cfg["n_inputs"]))
    rows, step = [], 0
    for task in range(1, cfg["n_tasks"] + 1):
        y = data_rng.integers(cfg["n_classes"], size=cfg["n_points"])
        start, restarted_before, curve = time.perf_counter(), net.restarted, []
        for s in range(cfg["steps_per_task"]):
            pick = data_rng.integers(cfg["n_points"], size=cfg["batch"])
            step += 1
            if not (method == "frozen" and task > 1):   # frozen learns only task 1
                activities = net.learn(x[pick], y[pick])
                if method == "refresh":
                    net.refresh(activities)
                elif method == "wake_up" and step % cfg["wake_every"] == 0:
                    net.wake_up(x)
                elif method == "partial_restart" and step % cfg["restart_every"] == 0:
                    net.partial_restart()
            # Score halfway through the task and near its end.
            if s in (cfg["steps_per_task"] // 2 - 1, cfg["steps_per_task"] - 1):
                curve.append(float((net.forward(x)[2].argmax(1) == y).mean()))
        rows.append(dict(
            task=task, halfway_accuracy=round(curve[0], 4), accuracy=round(curve[1], 4),
            sleeping_fraction=round(float(np.mean(np.concatenate(net.dormant(x)))), 4),
            avg_weight_size=round(float(np.mean([np.abs(w).mean() for w in net.W])), 5),
            cells_restarted=net.restarted - restarted_before,
            seconds=round(time.perf_counter() - start, 3)))
        log.info("task=%d accuracy=%.3f sleeping=%.3f restarted=%d", task, curve[1],
                 rows[-1]["sleeping_fraction"], rows[-1]["cells_restarted"])
    with open(folder / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    log.info("END")
    handler.close()
    return method, seed, rows[-1]["accuracy"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 seeds, 20 tasks")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--lr", type=float, default=CONFIG["lr"], help="learning speed")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    cfg = {**CONFIG, "lr": a.lr}
    if a.quick:
        cfg["n_tasks"], a.seeds = 20, 2
        if a.out == "results":
            a.out = "results_quick"
    jobs = [(m, s, cfg, a.out) for m in METHODS for s in range(a.seeds)]
    with ProcessPoolExecutor() as pool:
        for m, s, acc in pool.map(run, jobs):
            print(f"{m:16s} seed {s}: last-task accuracy {acc:.1%}", flush=True)
    print(f"Logs saved in {a.out}/logs. Next: python analyse.py --out {a.out}")
