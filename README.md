<p align="center"><img src="assets/banner.svg" alt="Xri0n: Traffic Prediction Using a Markov Chain" width="100%"></p>

**Markov Bonus Mini-Project, Option A** · Abdelrhman Elhawarry · ID 320210121

`01` [Model](#01--model) · `02` [Manual calculation](#02--manual-calculation) · `03` [Algorithm](#03--algorithm) · `04` [Code](#04--code) · `05` [Results](#05--results) · `06` [Interpretation](#06--interpretation)

---

## `01` · Model

The traffic on a road is observed every hour and is in one of three states: **Light**, **Moderate** or **Heavy**. The next state depends only on the current one (Markov assumption) and the transition probabilities stay constant. These probabilities are synthetic assignment inputs, not measured traffic data.

| Current \ Next | Light | Moderate | Heavy | Row sum |
|---|---|---|---|---|
| **Light** | 0.70 | 0.20 | 0.10 | 1 |
| **Moderate** | 0.30 | 0.50 | 0.20 | 1 |
| **Heavy** | 0.10 | 0.30 | 0.60 | 1 |

Initial distribution: `p(0) = [1, 0, 0]`.

<p align="center"><img src="assets/state_diagram.svg" alt="State-transition diagram" width="90%"></p>

<details><summary>Hand-drawn version</summary>

<p align="center"><img src="assets/hand_diagram.png" alt="Hand-drawn state diagram" width="70%"></p>
</details>

## `02` · Manual calculation

Update rule: $p_{t+1} = p_t\,T$

**Hour 1:** `p(1) = [0.70, 0.20, 0.10]`

**Hour 2:**

| State | Sum of all paths | Result |
|---|---|---|
| Light | 0.70×0.70 + 0.20×0.30 + 0.10×0.10 | **0.56** |
| Moderate | 0.70×0.20 + 0.20×0.50 + 0.10×0.30 | **0.27** |
| Heavy | 0.70×0.10 + 0.20×0.20 + 0.10×0.60 | **0.17** |

<p align="center"><img src="assets/two_hours.svg" alt="100 roads followed for two hours" width="90%"></p>

**Exact sequence** Light → Moderate → Heavy:

$$P = P(X_0{=}L)\cdot P(M \mid L)\cdot P(H \mid M) = 1 \times 0.20 \times 0.20 = 0.04$$

This is a single path. It differs from $P(X_2{=}H) = 0.17$, which adds every path that ends in Heavy.

## `03` · Algorithm

```text
MINI-FORWARD(p0, T, hours)
    history <- [p0]
    repeat hours times
        p <- last element of history
        for each next state j
            q[j] <- sum over current states i of p[i] * T[i][j]
        append q to history
    return history
```

```mermaid
flowchart LR
    A["p(0)"] --> B["multiply by T"]
    B --> C["store p(t+1)"]
    C --> D{"t = 20 ?"}
    D -- no --> B
    D -- yes --> E["table and plot"]
```

### Why this algorithm

| Choice | Why |
|---|---|
| Markov chain | The states are discrete and the next state depends only on the current one. There are no actions or rewards, so no MDP is needed. |
| Sum over current states | The next state can be reached from any of the three states. The law of total probability adds those paths. |
| Keep only the latest distribution for the next step | By the Markov property, `p(t)` holds everything needed to compute `p(t+1)`. |
| Mini-forward instead of listing paths | Listing every 20-hour path means 3²⁰ = 3,486,784,401 sequences. Mini-forward needs only 20 × 9 = 180 multiplications. |
| Multiplication only for a sequence | A sequence fixes the state at every hour, so there is one path and nothing to add. |
| Two starting points | Comparing them shows whether the initial condition still matters after 20 hours. |

**Complexity:** for `n` states and `H` hours, time is O(H·n²) and memory is O(H·n) because the history is kept for the table and plot.

## `04` · Code

The core of the solution:

```python
def step(p):
    return [sum(p[i] * T[i][j] for i in range(3)) for j in range(3)]


def mini_forward(p0, hours):
    history = [p0]
    for _ in range(hours):
        history.append(step(history[-1]))
    return history


def sequence_probability(p0, sequence):
    indices = [STATES.index(s) for s in sequence]
    prob = p0[indices[0]]
    for current, nxt in zip(indices, indices[1:]):
        prob *= T[current][nxt]
    return prob
```

| Function | What it does | Why it is separate |
|---|---|---|
| `step` | One hour forward | It is the single update rule, used by everything else. |
| `mini_forward` | Repeats `step` and keeps every hour | The table and plots need all hours, not only the last. |
| `sequence_probability` | Multiplies along one path | It answers a different question from `mini_forward`. |

<details><summary>Full program: <code>traffic_markov.py</code></summary>

```python
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STATES = ["Light", "Moderate", "Heavy"]

T = [
    [0.70, 0.20, 0.10],
    [0.30, 0.50, 0.20],
    [0.10, 0.30, 0.60],
]

HOURS = 20
OUT = Path(__file__).parent


def step(p):
    return [sum(p[i] * T[i][j] for i in range(3)) for j in range(3)]


def mini_forward(p0, hours):
    history = [p0]
    for _ in range(hours):
        history.append(step(history[-1]))
    return history


def sequence_probability(p0, sequence):
    indices = [STATES.index(s) for s in sequence]
    prob = p0[indices[0]]
    for current, nxt in zip(indices, indices[1:]):
        prob *= T[current][nxt]
    return prob


def print_table(title, history):
    print("\n" + title)
    print(f"{'Hour':>4} {'Light':>9} {'Moderate':>9} {'Heavy':>9}")
    for hour, p in enumerate(history):
        print(f"{hour:>4} {p[0]:>9.4f} {p[1]:>9.4f} {p[2]:>9.4f}")


def draw_state_diagram(path):
    pos = [(0.0, 2.6), (-2.3, -1.0), (2.3, -1.0)]
    colors = ["#cfe8cf", "#ffe2b3", "#f6c1c1"]
    radius = 0.62

    fig, ax = plt.subplots(figsize=(8, 7))
    for i, (x, y) in enumerate(pos):
        ax.add_patch(plt.Circle((x, y), radius, facecolor=colors[i], edgecolor="black"))
        ax.text(x, y, STATES[i], ha="center", va="center", fontsize=13, weight="bold")

        norm = (x * x + y * y) ** 0.5
        ux, uy = x / norm, y / norm
        cx, cy = x + ux * 0.85, y + uy * 0.85
        ax.add_patch(plt.Circle((cx, cy), 0.42, fill=False, edgecolor="black", zorder=0))
        tip = (x + ux * radius - uy * 0.27, y + uy * radius + ux * 0.27)
        ax.annotate("", xy=tip, xytext=(tip[0] + ux * 0.25, tip[1] + uy * 0.25),
                    arrowprops=dict(arrowstyle="-|>", color="black"))
        ax.text(cx + ux * 0.68, cy + uy * 0.68, f"{T[i][i]:.2f}", ha="center", va="center", fontsize=12)

    for i, (x1, y1) in enumerate(pos):
        for j, (x2, y2) in enumerate(pos):
            if i == j:
                continue
            dx, dy = x2 - x1, y2 - y1
            length = (dx * dx + dy * dy) ** 0.5
            ux, uy = dx / length, dy / length
            ox, oy = -uy * 0.2, ux * 0.2
            start = (x1 + ux * radius + ox, y1 + uy * radius + oy)
            end = (x2 - ux * radius + ox, y2 - uy * radius + oy)
            ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color="black"))
            lx = start[0] + (end[0] - start[0]) * 0.35 + ox * 1.1
            ly = start[1] + (end[1] - start[1]) * 0.35 + oy * 1.1
            ax.text(lx, ly, f"{T[i][j]:.2f}", ha="center", va="center", fontsize=12,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))

    ax.set_xlim(-4.6, 4.6)
    ax.set_ylim(-3.3, 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("State-transition diagram")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_history(history, title, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for j, name in enumerate(STATES):
        ax.plot(range(len(history)), [p[j] for p in history], marker="o", markersize=3, label=name)
    ax.set_title(title)
    ax.set_xlabel("Hour")
    ax.set_ylabel("Probability")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    for name, row in zip(STATES, T):
        assert abs(sum(row) - 1) < 1e-9, f"Row {name} does not sum to 1"
    print("All rows of T sum to 1.")

    from_light = mini_forward([1.0, 0.0, 0.0], HOURS)
    from_heavy = mini_forward([0.0, 0.0, 1.0], HOURS)

    print_table("Start from Light [1, 0, 0]", from_light)
    print_table("Start from Heavy [0, 0, 1]", from_heavy)

    seq = ["Light", "Moderate", "Heavy"]
    print(f"\nP({' -> '.join(seq)}) = {sequence_probability(from_light[0], seq):.4f}")

    print("\nDifference at hour 20:")
    for name, a, b in zip(STATES, from_light[-1], from_heavy[-1]):
        print(f"  {name:<9} {abs(a - b):.6f}")

    draw_state_diagram(OUT / "state_diagram.png")
    plot_history(from_light, "Start: Light [1, 0, 0]", OUT / "plot_from_light.png")
    plot_history(from_heavy, "Start: Heavy [0, 0, 1]", OUT / "plot_from_heavy.png")
    print("\nSaved state_diagram.png, plot_from_light.png, plot_from_heavy.png")


if __name__ == "__main__":
    main()
```
</details>

Run it with:

```bash
pip install matplotlib
python traffic_markov.py
```

For the interactive view, download the repository and open `gui.html` in a browser.

## `05` · Results

<p align="center"><img src="assets/convergence.svg" alt="Probabilities over 20 hours from both starting states" width="100%"></p>

<details><summary>Full table, hours 0 to 20</summary>

| Hour | Light (from Light) | Moderate | Heavy | Light (from Heavy) | Moderate | Heavy |
|---|---|---|---|---|---|---|
| 0 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| 1 | 0.7000 | 0.2000 | 0.1000 | 0.1000 | 0.3000 | 0.6000 |
| 2 | 0.5600 | 0.2700 | 0.1700 | 0.2200 | 0.3500 | 0.4300 |
| 3 | 0.4900 | 0.2980 | 0.2120 | 0.3020 | 0.3480 | 0.3500 |
| 4 | 0.4536 | 0.3106 | 0.2358 | 0.3508 | 0.3394 | 0.3098 |
| 5 | 0.4343 | 0.3168 | 0.2490 | 0.3784 | 0.3328 | 0.2888 |
| 6 | 0.4239 | 0.3199 | 0.2562 | 0.3936 | 0.3287 | 0.2777 |
| 7 | 0.4183 | 0.3216 | 0.2601 | 0.4019 | 0.3264 | 0.2717 |
| 8 | 0.4153 | 0.3225 | 0.2622 | 0.4064 | 0.3251 | 0.2685 |
| 9 | 0.4137 | 0.3230 | 0.2633 | 0.4089 | 0.3244 | 0.2668 |
| 10 | 0.4128 | 0.3232 | 0.2640 | 0.4102 | 0.3240 | 0.2658 |
| 11 | 0.4123 | 0.3234 | 0.2643 | 0.4109 | 0.3238 | 0.2653 |
| 12 | 0.4121 | 0.3234 | 0.2645 | 0.4113 | 0.3237 | 0.2650 |
| 13 | 0.4119 | 0.3235 | 0.2646 | 0.4115 | 0.3236 | 0.2649 |
| 14 | 0.4119 | 0.3235 | 0.2646 | 0.4116 | 0.3236 | 0.2648 |
| 15 | 0.4118 | 0.3235 | 0.2647 | 0.4117 | 0.3236 | 0.2648 |
| 16 | 0.4118 | 0.3235 | 0.2647 | 0.4117 | 0.3235 | 0.2647 |
| 17 | 0.4118 | 0.3235 | 0.2647 | 0.4117 | 0.3235 | 0.2647 |
| 18 | 0.4118 | 0.3235 | 0.2647 | 0.4118 | 0.3235 | 0.2647 |
| 19 | 0.4118 | 0.3235 | 0.2647 | 0.4118 | 0.3235 | 0.2647 |
| 20 | 0.4118 | 0.3235 | 0.2647 | 0.4118 | 0.3235 | 0.2647 |
</details>

| Hour 20 | Light | Moderate | Heavy |
|---|---|---|---|
| Start from Light | 0.4118 | 0.3235 | 0.2647 |
| Start from Heavy | 0.4118 | 0.3235 | 0.2647 |

## `06` · Interpretation

**Comparison.** At hour 0 the two runs are completely different. By hour 20 they differ by less than 0.00001, so the effect of the starting condition has faded.

**Long-run behaviour.** Both runs approach the stationary distribution, which satisfies $\pi = \pi T$ with $\pi_L + \pi_M + \pi_H = 1$:

$$\pi = \left[\tfrac{14}{34},\ \tfrac{11}{34},\ \tfrac{9}{34}\right] \approx [0.4118,\ 0.3235,\ 0.2647]$$

It is unique and reached from any start because every transition probability is positive.

**Limitation.** The probabilities are the same all day. Real traffic depends on the time: moving into Heavy traffic is much more likely during rush hour than at 3 a.m.

---

<p align="center"><sub>Xri<b>0</b>n</sub></p>
