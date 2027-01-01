"""Reproducible synthetic feeder service. Run python3 -m scripts.dispatch_demo."""

import argparse
import asyncio
import csv
import io
import json
import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from drt_sim.core.events.manager import EventManager
from drt_sim.models.event import Event, EventPriority, EventType
from scripts.dispatch_chart import paired_chart

START = datetime(2025, 1, 1, 8)
DOCS = Path(__file__).resolve().parents[1] / "docs" / "dispatch"
SCENARIOS = {"Rush hour": (40, False), "Rain": (40, True), "Off-peak": (24, False)}
POLICIES = ("Greedy", "LinUCB", "Thompson")
SEEDS = range(20)
LIMIT = 12 * 60


@dataclass(frozen=True)
class Request:
    at: int
    east: int
    north: int
    bags: bool
    draw: float


def requests(count, seed):
    rng = random.Random(seed)
    # Unique seconds keep arrival order stable. Weather never changes the arrivals.
    return [
        Request(
            t,
            rng.randint(3, 9),
            rng.choice([-2, -1, 1, 2]),
            rng.random() < 0.3,
            rng.random(),
        )
        for t in sorted(rng.sample(range(75 * 60), count))
    ]


@dataclass(frozen=True)
class Offer:
    kind: str
    drive: int
    walk: int
    wait: int
    features: tuple


def offers(rider, wet, available):
    """Only the chosen offer is observed. No policy sees a rider's random draw."""
    options = []
    for kind in ("Curb", "Stop"):
        blocks = abs(rider.north)
        drive = 30 * rider.east + (75 * blocks if kind == "Curb" else 0)
        walk = 80 * blocks if kind == "Stop" else 0
        wait = max(0, available - rider.at) + drive
        wait = max(wait, walk)
        if wait <= LIMIT:
            features = (1, wait / LIMIT, walk / 160, int(rider.bags), int(wet))
            options.append(Offer(kind, drive, walk, wait, features))
    return options


def accepts(rider, offer, wet):
    walking_cost = 0.32 + 0.65 * wet + 0.90 * rider.bags
    logit = 3.0 - 0.19 * offer.wait / 60 - walking_cost * offer.walk / 60
    return rider.draw < 1 / (1 + math.exp(-logit))


def dot(a, b):
    return sum(i * j for i, j in zip(a, b))


class Ridge:
    """Per-action ridge regression with an identity prior and rank-one updates."""

    def __init__(self, size=5):
        self.inverse = [[float(i == j) for j in range(size)] for i in range(size)]
        self.b = [0.0] * size

    def predict(self, x):
        v = [dot(row, x) for row in self.inverse]
        return dot(v, self.b), math.sqrt(max(0, dot(x, v)))

    def observe(self, x, reward):
        v = [dot(row, x) for row in self.inverse]
        denominator = 1 + dot(x, v)
        for i, row in enumerate(self.inverse):
            for j in range(len(row)):
                row[j] -= v[i] * v[j] / denominator
            self.b[i] += x[i] * reward


class Dispatcher:
    def __init__(self, name, seed):
        if name not in POLICIES:
            raise ValueError(name)
        self.name = name
        self.models = {arm: Ridge() for arm in ("Curb", "Stop")}
        self.rng = random.Random(seed + 10000)

    def choose(self, options):
        """Return both the decision and its pre-feedback scores for the replay."""
        if self.name == "Greedy":
            return min(options, key=lambda o: (o.wait, o.drive)), {}

        scores = {}
        for option in options:
            mean, uncertainty = self.models[option.kind].predict(option.features)
            # Independent arms allow scalar samples from each predictive distribution.
            bonus = 0.40 if self.name == "LinUCB" else self.rng.gauss(0, 0.40)
            exploration = bonus * uncertainty
            cost = 0.25 * option.drive / 420
            scores[option.kind] = (mean, exploration, cost, mean + exploration - cost)

        chosen = max(options, key=lambda o: scores[o.kind][-1])
        return chosen, scores

    def learn(self, offer, accepted):
        if self.name != "Greedy":
            self.models[offer.kind].observe(offer.features, int(accepted))


async def simulate(demand, policy, wet, seed):
    dispatcher = Dispatcher(policy, seed)
    free = [0, 0, 0]
    events = EventManager()
    rows = []

    def on_request(event):
        rider = demand[event.data["index"]]
        van = min(range(len(free)), key=free.__getitem__)
        available = free[van]
        options = offers(rider, wet, available)
        chosen, scores = dispatcher.choose(options) if options else (None, {})
        outcome = "No offer"
        if chosen:
            accepted = accepts(rider, chosen, wet)
            dispatcher.learn(chosen, accepted)
            outcome = "Served" if accepted else "Declined"
            if accepted:
                # Each van brings one rider back to the station before the next trip.
                free[van] = rider.at + chosen.wait + 30 + chosen.drive
        rows.append(
            {
                "at": rider.at,
                "x": rider.east,
                "y": rider.north,
                "bags": rider.bags,
                "options": {o.kind: o.wait for o in options},
                "scores": {
                    kind: [round(v, 6) for v in values]
                    for kind, values in scores.items()
                },
                "kind": chosen.kind if chosen else None,
                "wait": chosen.wait if chosen else None,
                "outcome": outcome,
                "walk": chosen.walk if chosen else None,
                "van": van + 1 if chosen else None,
                "available": available,
                "free": free.copy(),
            }
        )

    events.register_handler(EventType.REQUEST_RECEIVED, on_request)
    for index, rider in enumerate(demand):
        queued = events.publish_event(
            Event(
                id=f"request-{index:04}",
                event_type=EventType.REQUEST_RECEIVED,
                priority=EventPriority.NORMAL,
                timestamp=START + timedelta(seconds=rider.at),
                data={"index": index},
            )
        )
        if not queued:
            raise RuntimeError("Arrival was not queued")
    while (when := events.peek_next_event_time()) is not None:
        if not await events.process_events(when):
            raise RuntimeError(f"Failed to dispatch arrival at {when}")
    if len(rows) != len(demand):
        raise RuntimeError("Missing requests")
    return rows


def totals(rows):
    served = [r for r in rows if r["outcome"] == "Served"]
    return {
        "requests": len(rows),
        "served": len(served),
        "declined": sum(r["outcome"] == "Declined" for r in rows),
        "unavailable": sum(r["outcome"] == "No offer" for r in rows),
        "wait_seconds": sum(r["wait"] for r in served),
        "walk_seconds": sum(r["walk"] for r in served),
    }


async def experiment():
    replay = {}
    shifts = []
    for scenario, (count, wet) in SCENARIOS.items():
        replay[scenario] = {}
        for seed in SEEDS:
            demand = requests(count, seed)
            for policy in POLICIES:
                rows = await simulate(demand, policy, wet, seed)
                shifts.append(
                    dict(scenario=scenario, policy=policy, seed=seed, **totals(rows))
                )
                if seed == 0:
                    replay[scenario][policy] = rows
    return shifts, replay


def aggregate(shifts, scenario, policy):
    selected = [
        r for r in shifts if r["scenario"] == scenario and r["policy"] == policy
    ]
    served = sum(r["served"] for r in selected)
    requests = sum(r["requests"] for r in selected)
    wait = sum(r["wait_seconds"] for r in selected)
    return 100 * served / requests, wait / served / 60 if served else None


def render(shifts, replay):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=shifts[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(shifts)
    page = DOCS / "replay.html"
    marker = '<script type="application/json" id="trace">'
    head, tail = page.read_text(encoding="utf-8").split(marker, 1)
    data = json.dumps(replay, separators=(",", ":")).replace("<", r"\u003c")
    body = head + marker + "\n" + data + "\n</script>" + tail.split("</script>", 1)[1]
    return {
        DOCS / "shifts.csv": buf.getvalue(),
        DOCS / "pairs.svg": paired_chart(shifts),
        page: body,
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--write", action="store_true", help="Refresh replay records and CSV"
    )
    output.add_argument(
        "--check", action="store_true", help="Verify replay records and CSV"
    )
    args = parser.parse_args()
    shifts, replay = await experiment()
    print(f"Synthetic service | {len(shifts)} shifts | {len(SEEDS)} paired seeds")
    print("Scenario     Policy       Served    Mean wait")
    for scenario in SCENARIOS:
        for policy in POLICIES:
            rate, wait = aggregate(shifts, scenario, policy)
            minutes = f"{wait:.2f} min" if wait is not None else "n/a"
            print(f"{scenario:<12} {policy:<11} {rate:6.1f}%    {minutes}")
    if args.check or args.write:
        for path, text in render(shifts, replay).items():
            if args.check:
                if path.read_text(encoding="utf-8") != text:
                    raise SystemExit(f"Stale results in {path.name}")
                print(f"PASS {path.name}")
            else:
                path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
