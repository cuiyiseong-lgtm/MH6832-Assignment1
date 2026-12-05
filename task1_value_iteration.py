"""Common market model and Task 1: synchronous value iteration."""
from pathlib import Path

import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor


# Stock returns are in integer percentage points. Portfolio amounts are dollars.
UP = np.array([16] * 5 + [24] * 5)
DOWN = np.array([-16] * 10)
P_UP = np.arange(42, 62, 2) / 100
PORTFOLIOS = np.array([[4] * 10, [4] * 5 + [8] * 5, [0] * 5 + [14] * 5])
NAMES = np.array(["A", "B", "C"])
L, X0, H = 48, 72, 104
ALPHA, GAMMA = 0.015, 0.92
ETA = 1e-10
LOW, HIGH = -1, -2
RESULTS = Path("results")


class Market:
    """Tabulate one-step outcomes using integer cents for all comparisons."""

    def __init__(self):
        self.wealth = np.arange(L, H)
        self.start = X0 - L
        self.feasible = self.wealth[:, None] >= PORTFOLIOS.sum(axis=1)
        self.actions = [tuple(np.flatnonzero(row)) for row in self.feasible]
        self.feasible_pairs = list(zip(*np.nonzero(self.feasible)))
        self.bit_weights = 1 << np.arange(len(P_UP))
        up_moves = (np.arange(2 ** len(P_UP))[:, None] & self.bit_weights) != 0
        returns = np.where(up_moves, UP, DOWN)
        self.probability = np.prod(np.where(up_moves, P_UP, 1 - P_UP), axis=1)

        raw_cents = 100 * self.wealth[:, None, None] + (PORTFOLIOS @ returns.T)[None, :, :]
        self.reward = -np.expm1(-ALPHA * raw_cents / 100)
        self.destination = np.where(
            raw_cents < 100 * L,
            LOW,
            np.where(raw_cents >= 100 * H, HIGH, raw_cents // 100 - L),
        )

    def known_law(self):
        """Expected immediate rewards and nonterminal transition matrices."""
        reward_mean = self.reward @ self.probability
        n_states = len(self.wealth)
        transition = np.zeros((n_states, len(NAMES), n_states))
        for state, action in self.feasible_pairs:
            next_state = self.destination[state, action]
            continuing = next_state >= 0
            transition[state, action] = np.bincount(
                next_state[continuing],
                self.probability[continuing],
                minlength=n_states,
            )
        return reward_mean, transition


def action_values(market, law, value):
    """One-step values with terminal continuation equal to zero."""
    rewards, transitions = law
    return np.where(market.feasible, rewards + GAMMA * (transitions @ value), -np.inf)


def value_iteration(market, law):
    value = np.zeros(len(market.wealth))
    start_values = [value[market.start]]
    while True:
        updated = action_values(market, law, value).max(axis=1)
        change = np.max(np.abs(updated - value))
        value = updated
        start_values.append(value[market.start])
        if change <= ETA:
            greedy = action_values(market, law, value).argmax(axis=1)
            return value, greedy, start_values, change


def plot_lines(path, x, series, x_label, y_label, x_ticks, y_ticks, log_x=False):
    """Save a compact vector plot. Each series is a label and its y-values."""
    width, height = 456, 140
    chart = canvas.Canvas(str(path), pagesize=(width, height), invariant=1)
    chart.setTitle(y_label + " vs. " + x_label)
    left, right, bottom, top = 47, width - 17, 33, height - (25 if len(series) > 1 else 13)
    ink, grid = HexColor("#26394f"), HexColor("#dde5ed")
    x_axis = np.log10 if log_x else np.asarray
    xmin, xmax = x_axis([x_ticks[0], x_ticks[-1]])
    ymin, ymax = y_ticks[0], y_ticks[-1]

    def plot_x(value):
        return left + (x_axis(value) - xmin) / (xmax - xmin) * (right - left)

    def plot_y(value):
        return bottom + (value - ymin) / (ymax - ymin) * (top - bottom)

    chart.setFont("Helvetica", 9)
    chart.setFillColor(ink)
    chart.setStrokeColor(grid)
    chart.setLineWidth(0.55)
    for tick in y_ticks:
        y_pos = plot_y(tick)
        chart.line(left, y_pos, right, y_pos)
        chart.drawRightString(left - 6, y_pos - 3, f"{tick:g}")
    for tick in x_ticks:
        x_pos = plot_x(tick)
        chart.line(x_pos, bottom, x_pos, bottom - 3)
        chart.drawCentredString(x_pos, bottom - 14, f"{tick:,}")
    chart.setStrokeColor(ink)
    chart.line(left, bottom, right, bottom)
    chart.line(left, bottom, left, top)
    chart.setFont("Helvetica", 10)
    chart.drawCentredString((left + right) / 2, 5, x_label)
    chart.saveState()
    chart.translate(10, (bottom + top) / 2)
    chart.rotate(90)
    chart.drawCentredString(0, 0, y_label)
    chart.restoreState()

    colors = ("#174778", "#b35615", "#087e71")
    dash_patterns = ((), (6, 3), (2, 2))
    for index, (label, values) in enumerate(series):
        color = HexColor(colors[index])
        chart.setStrokeColor(color)
        chart.setFillColor(color)
        chart.setLineWidth(1.5)
        chart.setDash(dash_patterns[index])
        path_line = chart.beginPath()
        points = [(plot_x(n), plot_y(v)) for n, v in zip(x, values)]
        path_line.moveTo(*points[0])
        for point in points[1:]:
            path_line.lineTo(*point)
        chart.drawPath(path_line)
        chart.setDash()
        if len(points) <= 12:
            for x_pos, y_pos in points:
                chart.circle(x_pos, y_pos, 2.4, stroke=0, fill=1)
        if len(series) > 1:
            legend_x = left + index * 132
            legend_y = height - 9
            chart.setDash(dash_patterns[index])
            chart.line(legend_x, legend_y, legend_x + 17, legend_y)
            chart.setDash()
            chart.setFillColor(ink)
            chart.setFont("Helvetica", 9)
            chart.drawString(legend_x + 22, legend_y - 3, label)
    chart.save()


def main():
    RESULTS.mkdir(exist_ok=True)
    market = Market()
    value, greedy, history, change = value_iteration(market, market.known_law())
    n = len(history) - 1
    tick_step = 50
    last_tick = tick_step * ((n + tick_step - 1) // tick_step)
    plot_lines(
        RESULTS / "value_iteration.pdf",
        range(n + 1),
        [("Value iteration", history)],
        "Sweep k",
        "Value at x0",
        range(0, last_tick + 1, tick_step),
        range(0, 11, 2),
    )
    print(f"Figure 1: {n} sweeps, last change {change:.3e}, eta = {ETA:g}")
    print(f"v(x0) = {value[market.start]:.10f}; greedy portfolio {NAMES[greedy[market.start]]}")
    mean = P_UP * UP / 100 + (1 - P_UP) * DOWN / 100
    variance = P_UP * (1 - P_UP) * ((UP - DOWN) / 100) ** 2
    print("Portfolio mean and variance of weekly dollar gain:")
    for name, mu, var in zip(NAMES, PORTFOLIOS @ mean, PORTFOLIOS**2 @ variance):
        print(f"  {name}: mean {mu:.6f}, variance {var:.6f}")


if __name__ == "__main__":
    main()
