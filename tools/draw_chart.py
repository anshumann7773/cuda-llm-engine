"""Draws docs/speed.svg from the measured numbers in results/."""
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OURS, PYTORCH = "#257de0", "#f47230"
INK, GRAY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LEFT, PLOT, TOP, BAND, BAR = 260, 430, 92, 34, 20


def bar(x, y, width):
    """A bar with round corners at the end only."""
    r = min(4, width / 2)
    return (f"M{x} {y}h{width - r:.1f}q{r} 0 {r} {r}v{BAR - 2 * r}q0 {r} -{r} {r}h-{width - r:.1f}z")


def draw(rows, device):
    """rows: (name, tokens per second, color)"""
    step = next(s for s in (50, 100, 200, 250, 500, 1000) if max(r[1] for r in rows) / s <= 6)
    top = step * -(-max(r[1] for r in rows) // step)
    height = TOP + BAND * len(rows) + 40
    bottom = TOP + BAND * len(rows)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" width="760" height="{height}" '
           'font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="13" role="img">',
           "<title>Tokens written per second, for each engine version and for PyTorch</title>",
           f'<rect width="760" height="{height}" fill="#ffffff"/>',
           f'<text x="20" y="30" font-size="17" font-weight="600" fill="{INK}">Writing speed, tokens per second</text>',
           f'<text x="20" y="50" fill="{GRAY}">SmolLM2-135M on a {escape(device)}, higher is better</text>']
    for x, color, name in ((20, OURS, "This engine"), (125, PYTORCH, "PyTorch")):
        svg.append(f'<rect x="{x}" y="63" width="10" height="10" rx="2" fill="{color}"/>'
                   f'<text x="{x + 16}" y="72" fill="{GRAY}">{name}</text>')
    for value in range(0, int(top) + 1, step):
        x = LEFT + PLOT * value / top
        svg.append(f'<path d="M{x:.1f} {TOP}V{bottom}" stroke="{AXIS if value == 0 else GRID}"/>'
                   f'<text x="{x:.1f}" y="{bottom + 20}" text-anchor="middle" fill="{GRAY}">{value:,}</text>')
    for i, (name, speed, color) in enumerate(rows):
        y, width = TOP + BAND * i + (BAND - BAR) / 2, PLOT * speed / top
        svg.append(f'<text x="{LEFT - 10}" y="{y + 15}" text-anchor="end" fill="{INK}">{escape(name)}</text>'
                   f'<path d="{bar(LEFT, y, width)}" fill="{color}"/>'
                   f'<text x="{LEFT + width + 7:.1f}" y="{y + 15}" fill="{INK}">{speed:,.0f}</text>')
    return "\n".join(svg + ["</svg>"]) + "\n"


def main():
    ours = json.loads((ROOT / "results/benchmark_cuda.json").read_text())
    pytorch = json.loads((ROOT / "results/benchmark_pytorch.json").read_text())
    rows = [(name, speed["writing"], color) for data, color in ((ours, OURS), (pytorch, PYTORCH))
            for name, speed in data["tokens_per_second"].items()]
    (ROOT / "docs/speed.svg").write_text(draw(rows, ours["device"]))


if __name__ == "__main__":
    main()
