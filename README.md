# MH6832 Assignment 1 — Portfolio optimization in a binomial market

The experiments share a ten-stock weekly market, a whole-dollar wealth grid from 48 through 103, and three fixed-dollar portfolios. Initial wealth is 72, the upper exit threshold is 104, and the utility and discount parameters are 0.015 and 0.92. The model uses investment amounts in dollars and computes the post-trade wealth in integer cents before applying the grid projection.

## Setup

Use Python 3.12 and pip. Run the commands from the root of this repository. The virtual environment and generated plots are local to that directory.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 reportlab==4.4.9
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two lines.

## Reproduce the report

Run these commands from the repo root after activating the environment. Each script can be run independently and creates `results/` as needed. Task 2 imports the shared model and value-iteration routine. Task 3 imports the model and policy-evaluation routines and computes the reference value when it runs.

```sh
python task1_value_iteration.py
python task2_policy_iteration.py
python task3_monte_carlo.py
```

| Task | Method and report outputs |
| --- | --- |
| 1 | Synchronous value iteration enumerates all 1,024 weekly outcomes under their joint law. `results/value_iteration.pdf` is Figure 1. The terminal output gives the number of sweeps, the final value and the greedy portfolio at initial wealth. |
| 2 | Policy iteration solves the linear evaluation system and keeps the current action in a numerical tie. `results/policy_iteration.pdf` is Figure 2 and `results/table1.csv` is Table 1. The terminal output compares Task 1 and Task 2 over the whole wealth grid. |
| 3 | First-visit Monte Carlo control samples weekly stock moves. Three runs train for 20,000 episodes each. At six checkpoints the frozen policies are evaluated using the known market law, including each on-policy run's fixed exploration rate. `results/exploration_sensitivity.pdf` is Figure 3, `results/checkpoints.csv` supplies the plotted values and greedy portfolios, and `results/table2.csv` is Table 2. |

Task 1 uses a stopping tolerance of `1e-10`. Task 2 checks the linear-system residual at `1e-11`, treats differences within `1e-12` as ties, and checks value agreement at `1e-8`.

In Task 3, the exploring-start run uses seed 1729 and samples uniformly from the feasible starting pairs. The fixed-epsilon runs use rates 0.10 and 0.30, with seeds 1730 and 1731. All runs start with zero action values and portfolio A as the greedy action. Exact action-value ties use portfolio order A, B, C. Checkpoints are 100, 500, 2,000, 5,000, 10,000, and 20,000 episodes. The pilot runs use seeds 4061 and 4062 with 500 episodes each. Table 2 uses 10,000 fresh episodes per policy from wealth 72, with seeds 2701 and 2702 for the exploring-starts greedy and the 0.30-epsilon policy, respectively.
