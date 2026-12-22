# Can a neural network keep learning?

A small, repeatable first experiment on **loss of plasticity**: a network slowly losing its ability to learn new things.

This is step 1 of a larger plan to compare the same fixes on a simulated four-legged robot (Slippery Ant). **There is no robot in this version.** Built with help from Claude.

## The experiment

A small network learns 100 tasks in a row. The input points stay the same, but every task has new random labels. All tasks are equally hard, so a falling score means the network has become worse at learning.

| Version | What it does |
|---|---|
| `no_fix` | **Main baseline.** Normal learning, no fix |
| `frozen` | Second baseline. Stops learning after task 1 |
| `refresh` | Restarts a few of the least useful cells at a time (simplified from [Dohare et al., 2024](https://www.nature.com/articles/s41586-024-07711-7)) |
| `wake_up` | Restarts only sleeping cells (based on [Sokar et al., 2023](https://proceedings.mlr.press/v202/sokar23a.html)) |
| `partial_restart` | Restarts the last two layers at intervals (based on [Nikishin et al., 2022](https://proceedings.mlr.press/v162/nikishin22a.html)) |

These are our own short versions of the fixes, not the authors' code.

## Results

Average accuracy on the last 10 tasks, 10 seeds (repeat runs) per version. Random guessing gives about 10%.

| Version | Learning speed 0.003 | Learning speed 0.001 |
|---|---|---|
| `no_fix` | 13.3% | 12.8% |
| `frozen` | 9.9% | 9.8% |
| `refresh` | 91.4% | **98.5%** |
| `wake_up` | **97.5%** | 85.3% |
| `partial_restart` | 65.6% | 88.4% |

![Accuracy at learning speed 0.003](results/accuracy.png)

1. The baseline lost its ability to learn. At speed 0.003 it went from 100% on task 1 to about 13%.
2. All three fixes ended far above the baseline at both speeds.
3. **There is no overall winner yet.** `wake_up` was best at one learning speed and `refresh` at the other.

## Run it

```
pip install -r requirements.txt
python test_experiment.py
python experiment.py --quick
python analyse.py --out results_quick
```

Full runs (a few minutes each):

```
python experiment.py
python analyse.py
python experiment.py --lr 0.001 --out results_slower_learning
python analyse.py --out results_slower_learning
```

Tested with Python 3.13, NumPy 2.5 and Matplotlib 3.11. The same seed gives the same scores on the same setup; other versions or computers may differ slightly.

## What is recorded

The original logs are in `logs.zip` inside each results folder. Each run (one version, one seed) has:

| File | Contents |
|---|---|
| `config.json` | Version, seed, all settings, Python and NumPy versions |
| `metrics.csv` | For each task: accuracy halfway and at the end, sleeping cells, average weight size, cells restarted, time taken |
| `run.log` | Start, end and progress, with times |

`summary.csv` includes the **struggle point**: the number of task changes before the 5-task average accuracy falls below 80%. Because it needs 5 tasks, the lowest possible value is 4.

## Limits

- Made-up data and a very small network. Results may not carry over to robots.
- Only two learning speeds were tried, and the fixes' own settings were not tuned. This matters for ranking them.
- Settings were chosen after short trial runs. The timing of `wake_up` and `partial_restart` was also changed after early runs, so restarts would not line up with task changes or scoring. All results shown are from full reruns after that.
- We do not claim this comparison is new.
