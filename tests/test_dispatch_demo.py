"""Checks for the stand-alone synthetic dispatch comparison."""

import asyncio
import math
import unittest
from collections import Counter

from scripts.dispatch_demo import (
    LIMIT,
    POLICIES,
    SCENARIOS,
    SEEDS,
    Dispatcher,
    Request,
    Ridge,
    aggregate,
    experiment,
    offers,
    requests,
    simulate,
    totals,
)


class DispatchTests(unittest.TestCase):
    def test_walk_and_drive_overlap(self):
        rider = Request(0, 3, 2, False, 0)
        curb, stop = offers(rider, False, 0)
        self.assertEqual((stop.drive, stop.walk, stop.wait), (90, 160, 160))
        self.assertEqual((curb.drive, curb.walk, curb.wait), (240, 0, 240))

    def test_last_possible_offer(self):
        rider = Request(25, 3, 2, False, 0)
        last = rider.at + LIMIT - 90
        self.assertEqual([x.wait for x in offers(rider, True, last)], [LIMIT])
        self.assertFalse(offers(rider, True, last + 1))

    def test_paired_arrivals(self):
        self.assertEqual(requests(40, 0), requests(40, 0))
        self.assertNotEqual(requests(40, 0), requests(40, 1))
        self.assertEqual(len({r.at for r in requests(40, 0)}), 40)

    def test_ridge_includes_negative_feedback(self):
        model = Ridge(2)
        x = (1, 0)
        self.assertEqual(model.predict(x), (0, 1))
        model.observe(x, 1)
        self.assertEqual(model.predict(x), (0.5, math.sqrt(0.5)))
        model.observe(x, 0)
        mean, uncertainty = model.predict(x)
        self.assertAlmostEqual(mean, 1 / 3)
        self.assertAlmostEqual(uncertainty, math.sqrt(1 / 3))
        self.assertEqual(model.predict((0, 1)), (0, 1))

    def test_feedback_only_changes_seen_arm(self):
        for name in ("LinUCB", "Thompson"):
            policy = Dispatcher(name, 7)
            curb, _ = offers(requests(40, 0)[0], True, 0)
            unseen = policy.models["Stop"].predict(curb.features)
            policy.learn(curb, True)
            self.assertGreater(policy.models["Curb"].predict(curb.features)[0], 0)
            self.assertEqual(policy.models["Stop"].predict(curb.features), unseen)

    def test_event_time_order_and_reservations(self):
        demand = [Request(t, 9, 2, True, 0) for t in range(1, 5)]
        demand.append(Request(0, 9, 2, True, 0.9999))
        rows = asyncio.run(simulate(demand, "Greedy", True, 0))
        self.assertEqual([r["at"] for r in rows], list(range(5)))
        self.assertEqual(rows[0]["outcome"], "Declined")
        self.assertEqual(rows[0]["free"], [0, 0, 0])
        self.assertEqual(rows[3]["free"], [571, 572, 573])
        self.assertEqual(rows[4]["outcome"], "No offer")
        self.assertEqual(rows[4]["free"], rows[3]["free"])
        sums = totals(rows)
        self.assertEqual(sums["served"], 3)
        self.assertEqual(sums["wait_seconds"], 3 * 270)

    def test_aggregate_weights_wait_by_served_count(self):
        rows = [
            dict(
                scenario="Rain",
                policy="Greedy",
                requests=4,
                served=count,
                wait_seconds=seconds,
            )
            for count, seconds in [(1, 60), (3, 540), (0, 0)]
        ]
        rate, wait = aggregate(rows, "Rain", "Greedy")
        self.assertAlmostEqual(rate, 100 / 3)
        self.assertEqual(wait, 2.5)
        self.assertEqual(aggregate(rows[-1:], "Rain", "Greedy"), (0, None))


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shifts, cls.replay = asyncio.run(experiment())

    def test_complete_paired_design(self):
        observed = Counter((s["scenario"], s["seed"], s["policy"]) for s in self.shifts)
        expected = Counter(
            (c, k, p) for c in SCENARIOS for k in SEEDS for p in POLICIES
        )
        self.assertEqual(observed, expected)
        for row in self.shifts:
            self.assertEqual(row["requests"], SCENARIOS[row["scenario"]][0])
            self.assertEqual(
                row["requests"], row["served"] + row["declined"] + row["unavailable"]
            )

    def test_replay_uses_identical_requests_across_policies(self):
        for runs in self.replay.values():
            people = [
                [(r["at"], r["x"], r["y"], r["bags"]) for r in rows]
                for rows in runs.values()
            ]
            self.assertTrue(all(x == people[0] for x in people))

    def test_replay_choice_matches_scores(self):
        for runs in self.replay.values():
            for policy, rows in runs.items():
                for row in rows:
                    if not row["kind"]:
                        self.assertFalse(row["options"])
                    elif policy == "Greedy":
                        self.assertEqual(row["wait"], min(row["options"].values()))
                    else:
                        scores = row["scores"]
                        self.assertEqual(set(scores), set(row["options"]))
                        self.assertEqual(
                            scores[row["kind"]][-1], max(v[-1] for v in scores.values())
                        )
                        for mean, bonus, cost, score in scores.values():
                            self.assertAlmostEqual(mean + bonus - cost, score, places=5)

    def test_featured_request(self):
        runs = self.replay["Rain"]
        for name, rows in runs.items():
            row = rows[1]
            self.assertEqual(
                (row["at"], row["x"], row["y"], row["bags"]), (115, 9, -2, True)
            )
            expected = (
                ("Curb", 420, 0, "Served")
                if name == "Thompson"
                else ("Stop", 270, 160, "Declined")
            )
            self.assertEqual(
                (row["kind"], row["wait"], row["walk"], row["outcome"]), expected
            )

    def test_featured_capacity_limit(self):
        rain = self.replay["Rain"]
        blocked = rain["Thompson"][33]
        self.assertEqual(blocked["outcome"], "No offer")
        self.assertEqual(blocked["free"], rain["Thompson"][32]["free"])
        self.assertEqual(blocked["available"], min(blocked["free"]))
        for name in ("Greedy", "LinUCB"):
            self.assertEqual(rain[name][33]["kind"], "Stop")

    def test_rain_keeps_requests_and_changes_behavior(self):
        for name in POLICIES:
            dry = self.replay["Rush hour"][name]
            wet = self.replay["Rain"][name]
            for a, b in zip(dry, wet, strict=True):
                for field in ("at", "x", "y", "bags"):
                    self.assertEqual(a[field], b[field])
            self.assertNotEqual(totals(dry), totals(wet))
