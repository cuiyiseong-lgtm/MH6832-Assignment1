"""Task 2: exact-law policy evaluation and greedy policy iteration."""
import csv

import numpy as np

from task1_value_iteration import (
    GAMMA,
    L,
    NAMES,
    RESULTS,
    Market,
    action_values,
    plot_lines,
    value_iteration,
)


EVAL_TOL = 1e-11
TIE_TOL = 1e-12
AGREEMENT_TOL = 1e-8
TABLE_WEALTH = (52, 64, 72, 89)


def policy_weights(market, greedy, epsilon=0.0):
    """All feasible actions participate in the uniform exploration component."""
    weights = epsilon * market.feasible / market.feasible.sum(axis=1, keepdims=True)
    weights[np.arange(len(greedy)), greedy] += 1 - epsilon
    return weights


def evaluate_policy(law, weights):
    reward_mean, transition = law
    reward_policy = np.sum(weights * reward_mean, axis=1)
    transition_policy = np.einsum("sa,sat->st", weights, transition)
    system = np.eye(len(weights)) - GAMMA * transition_policy
    value = np.linalg.solve(system, reward_policy)
    residual = np.max(np.abs(system @ value - reward_policy))
    if residual > EVAL_TOL:
        raise ArithmeticError(f"Policy evaluation residual {residual:g} exceeds {EVAL_TOL:g}")
    return value


def policy_iteration(market, law):
    greedy = np.array([actions[-1] for actions in market.actions])
    rows = np.arange(len(greedy))
    policies = [greedy.copy()]
    start_values = []
    while True:
        value = evaluate_policy(law, policy_weights(market, greedy))
        start_values.append(value[market.start])
        q = action_values(market, law, value)
        best = q.argmax(axis=1)
        improved = np.where(q[rows, best] - q[rows, greedy] <= TIE_TOL, greedy, best)
        if np.array_equal(improved, greedy):
            return value, policies, start_values
        greedy = improved
        policies.append(greedy.copy())


def main():
    RESULTS.mkdir(exist_ok=True)
    market = Market()
    law = market.known_law()
    value, policies, history = policy_iteration(market, law)
    vi_value, vi_greedy, _, _ = value_iteration(market, law)
    difference = np.max(np.abs(value - vi_value))
    if difference > AGREEMENT_TOL:
        raise ArithmeticError("Task 1 and Task 2 values disagree")
    different = market.wealth[vi_greedy != policies[-1]]
    print(f"Figure 2: {len(history) - 1} improvements; v*(x0) = {value[market.start]:.10f}")
    print(f"Max VI/PI value difference = {difference:.3e}; differing portfolios at {different.tolist()}")
    print("Round values:", ", ".join(f"{v:.10f}" for v in history))

    rounds = range(len(history))
    plot_lines(
        RESULTS / "policy_iteration.pdf",
        rounds,
        [("Policy iteration", history)],
        "Policy round j",
        "Value at x0",
        rounds,
        range(4, 10),
    )
    first = policies[min(1, len(policies) - 1)]
    columns = (policies[0], first, policies[-1])
    with (RESULTS / "table1.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["wealth", "initial_portfolio", "after_first_improvement", "final_portfolio"])
        for wealth in TABLE_WEALTH:
            row = [wealth, *(NAMES[policy[wealth - L]] for policy in columns)]
            writer.writerow(row)
            print(*row)


if __name__ == "__main__":
    main()
