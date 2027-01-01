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
