"""Draw the two paired shift distributions used in the README."""

from collections import Counter


def paired_chart(shifts):
    runs = {(s["scenario"], s["seed"], s["policy"]): s["served"] for s in shifts}
    seeds = sorted({s["seed"] for s in shifts})
    series = {
        label: Counter(
            runs[scenario, seed, "Thompson"] - runs[scenario, seed, "Greedy"]
            for seed in seeds
        )
        for scenario, label in (("Rush hour", "Dry"), ("Rain", "Rain"))
    }
    lo = min(-1, min(min(row) for row in series.values()))
    hi = max(1, max(max(row) for row in series.values()))
    gap = min(19, 100 / max(max(row.values()) for row in series.values()))
    radius = min(8.0, 0.435 * gap)

    def x(delta):
        return round(208 + (delta - lo) * 484 / (hi - lo), 2)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 365" width="740" height="365" role="img" aria-labelledby="title desc">',
        '<title id="title">Riders served by Thompson sampling minus riders served by greedy dispatch</title>',
        '<desc id="desc">Each dot represents one matched pair of synthetic shifts. Dots to the right of zero mean Thompson served more riders.</desc>',
        '<rect width="740" height="365" rx="9" fill="#f9f8f2"/>',
        '<g fill="#112f42" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Arial,sans-serif">',
        '<text x="23" y="36" font-size="23" font-weight="650">Difference in riders served per shift</text>',
        '<text x="23" y="63" fill="#455b65" font-size="17">Thompson sampling minus greedy dispatch</text>',
        '<circle cx="506" cy="56" r="7" fill="#145eab"/>',
        '<text x="522" y="62" font-size="17">One pair of shifts</text>',
    ]
    for delta in range(lo, hi + 1):
        pos = x(delta)
        color = "#112f42" if delta == 0 else "#d8dcd7"
        svg += [
            f'<path d="M{pos} 88V314" stroke="{color}" stroke-width="{1.8 if delta == 0 else 1}"/>',
            f'<text x="{pos}" y="343" text-anchor="middle" font-size="17">{delta:+d}</text>'
            if delta
            else f'<text x="{pos}" y="343" text-anchor="middle" font-size="18" font-weight="700">0</text>',
        ]
    for index, (label, counts) in enumerate(series.items()):
        y = 195 + index * 119
        wins = sum(n for d, n in counts.items() if d > 0)
        svg.extend(
            [
                f'<text x="23" y="{y - 46}" font-size="24" font-weight="650">{label}</text>',
                f'<text x="23" y="{y - 20}" font-size="16" fill="#455b65">Ahead in {wins} of {len(seeds)}</text>',
                f'<path d="M183 {y}H716" stroke="#a5b3b3"/>',
            ]
        )
        for delta, n in sorted(counts.items()):
            for i in range(n):
                svg.append(
                    f'<circle cx="{x(delta)}" cy="{y - 12 - i * gap:.2f}" r="{radius:.2f}" fill="#145eab"/>'
                )
    svg.extend(["</g>", "</svg>"])
    return "\n".join(svg) + "\n"
