"""Task 3: first-visit Monte Carlo control and fresh exit simulations."""
import csv

import numpy as np

from task1_value_iteration import GAMMA, HIGH, LOW, NAMES, P_UP, RESULTS, Market, plot_lines
from task2_policy_iteration import evaluate_policy, policy_iteration, policy_weights


EPSILONS = (0.10, 0.30)
RUNS = (
    ("Exploring starts", 0.0, 1729, True),
    ("Epsilon = 0.10", EPSILONS[0], 1730, False),
    ("Epsilon = 0.30", EPSILONS[1], 1731, False),
)
CHECKPOINTS = (100, 500, 2_000, 5_000, 10_000, 20_000)
PILOT_N, PILOT_SEEDS = 500, (4061, 4062)
TEST_N, TEST_SEEDS = 10_000, (2701, 2702)
TEST_RUNS = (0, 2)


class Simulator:
    """Simulate one episode at a time with independent weekly stock draws."""

    def __init__(self, market, seed):
        self.market = market
        return_seed, action_seed = np.random.SeedSequence(seed).spawn(2)
        self.outcomes = self.weekly_outcomes(np.random.default_rng(return_seed))
        self.actions = np.random.default_rng(action_seed)

    def weekly_outcomes(self, rng):
        while True:
            # Batch the RNG calls; each row is an independent vector of stock moves.
            ups = rng.random((4096, len(P_UP))) < P_UP
            yield from ups @ self.market.bit_weights

    def episode(self, greedy, epsilon, exploring_starts=False, record=True):
        state = self.market.start
        first_action = None
        if exploring_starts:
            index = self.actions.integers(len(self.market.feasible_pairs))
            state, first_action = self.market.feasible_pairs[index]

        history = []
        weeks = 0
        while state >= 0:
            if first_action is not None:
                action = first_action
                first_action = None
            elif epsilon > 0 and self.actions.random() < epsilon:
                feasible = self.market.actions[state]
                action = feasible[self.actions.integers(len(feasible))]
            else:
                action = greedy[state]

            outcome = next(self.outcomes)
            if record:
                history.append((state, action, self.market.reward[state, action, outcome]))
            state = self.market.destination[state, action, outcome]
            weeks += 1
        return history, state, weeks


def train(market, epsilon, seed, exploring_starts):
    n_states = len(market.wealth)
    q = np.zeros((n_states, len(NAMES)))
    visits = np.zeros_like(q, dtype=np.int64)
    greedy = np.array([actions[0] for actions in market.actions])
    simulator = Simulator(market, seed)
    checkpoints = {}
    for episode_n in range(1, CHECKPOINTS[-1] + 1):
        history, _, _ = simulator.episode(greedy, epsilon, exploring_starts)

        # Walking backward computes every return. Repeated pairs get overwritten
        # so the only return kept for a pair is the one at its first visit.
        first_returns = {}
        discounted_return = 0.0
        for state, action, reward in reversed(history):
            discounted_return = reward + GAMMA * discounted_return
            first_returns[state, action] = discounted_return

        for (state, action), observed_return in first_returns.items():
            visits[state, action] += 1
            q[state, action] += (observed_return - q[state, action]) / visits[state, action]

        for state in {state for state, _ in first_returns}:
            feasible = market.actions[state]
            greedy[state] = max(feasible, key=lambda action: q[state, action])

        if episode_n in CHECKPOINTS:
            checkpoints[episode_n] = greedy.copy()

    return checkpoints


def exit_statistics(market, greedy, epsilon, seed, episodes):
    simulator = Simulator(market, seed)
    counts = {LOW: 0, HIGH: 0}
    weeks = []
    for _ in range(episodes):
        _, exit_state, length = simulator.episode(greedy, epsilon, record=False)
        counts[exit_state] += 1
        weeks.append(length)
    return counts[LOW] / episodes, counts[HIGH] / episodes, float(np.mean(weeks))


def main():
    RESULTS.mkdir(exist_ok=True)
    market = Market()
    law = market.known_law()
    optimal_value, _, _ = policy_iteration(market, law)
    reference = optimal_value[market.start]
    print(f"Reference value at x0 = {reference:.10f}")
    for label, choice, seed in zip(("A everywhere", "Largest feasible"), (0, -1), PILOT_SEEDS):
        policy = np.array([actions[choice] for actions in market.actions])
        _, _, pilot_mean = exit_statistics(market, policy, 0.0, seed, PILOT_N)
        print(f"Pilot: {label}, {PILOT_N} fresh episodes, mean {pilot_mean:.3f} weeks")

    series = []
    final_policies = []
    with (RESULTS / "checkpoints.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "episodes", "value_at_x0", "optimality_gap", "greedy_at_x0"])
        for label, epsilon, seed, exploring in RUNS:
            snapshots = train(market, epsilon, seed, exploring)
            gap_series = []
            for episode_n, greedy in snapshots.items():
                value = evaluate_policy(law, policy_weights(market, greedy, epsilon))[market.start]
                gap = reference - value
                # Suppress roundoff around zero without hiding meaningful gaps.
                if abs(gap) < 1e-12:
                    gap = 0.0
                row = (label, episode_n, f"{value:.10f}", f"{gap:.10f}", NAMES[greedy[market.start]])
                writer.writerow(row)
                print(*row)
                gap_series.append(gap)
            series.append((label, gap_series))
            final_policies.append(snapshots[CHECKPOINTS[-1]])

    upper_gap = max(max(gaps) for _, gaps in series)
    tick_step = max(0.25, float(np.ceil(upper_gap / 5 * 4) / 4))
    plot_lines(
        RESULTS / "exploration_sensitivity.pdf",
        CHECKPOINTS,
        series,
        "Training episodes n (log scale)",
        "Optimality gap",
        CHECKPOINTS,
        np.arange(6) * tick_step,
        log_x=True,
    )
    with (RESULTS / "table2.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["policy", "fresh_episodes", "low_fraction", "high_fraction", "mean_weeks"])
        for index, seed in zip(TEST_RUNS, TEST_SEEDS):
            label, epsilon, _, _ = RUNS[index]
            stats = exit_statistics(market, final_policies[index], epsilon, seed, TEST_N)
            row = (label, TEST_N, *(f"{stat:.4f}" for stat in stats))
            writer.writerow(row)
            print(*row)


if __name__ == "__main__":
    main()
