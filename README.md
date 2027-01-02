# On-demand transit dispatch

Would you walk two blocks in the rain to save two and a half minutes? In this simulation, the rider has luggage. **They turn down the faster pickup.**

<a href="https://amodevinc.github.io/amodevinc/dispatch/">
  <picture>
    <source media="(max-width: 640px)" srcset="https://raw.githubusercontent.com/amodevinc/DRT-Research/master/docs/dispatch/decision-mobile.svg">
    <img src="docs/dispatch/decision.svg" width="100%" alt="Synthetic request 02. Greedy dispatch offers a shared stop in 4 minutes 30 seconds. The rider declines. Thompson sampling offers a curb pickup in 7 minutes. The rider accepts.">
  </picture>
</a>

**[Replay the morning](https://amodevinc.github.io/amodevinc/dispatch/)** · [Try the smaller model](https://alainmorris.com/projects/drt-mobility-simulation#model-heading) · [Inspect the policies](scripts/dispatch_demo.py) · [Run the experiment](#run-the-experiment)

I built a demand-responsive transport simulator to study what happens when riders can refuse an offer. **Mean wait only counts riders who get a ride.** A policy can look fast while leaving more people behind.

My [original study](https://alainmorris.com/projects/drt-mobility-simulation) compared greedy dispatch, LinUCB and Thompson sampling across **900 runs and 45 scenarios**. The replay below is a separate, smaller experiment. It uses the simulator’s [event queue](drt_sim/core/events/manager.py), three vans and synthetic requests so you can inspect every decision without a dataset.

## Replay the morning

[Open the replay in your browser](https://amodevinc.github.io/amodevinc/dispatch/). Step through the same 40 requests under three dispatch policies.

[Offline HTML](docs/dispatch/replay.html) · The same example also works without a connection.

1. Start at **Rain, request 02**. Greedy and LinUCB both offer the shared stop. The walk takes 2 minutes 40 seconds, included in the pickup time.
2. Select **Thompson** and expand **Why did Thompson choose this pickup?** Its exploration draw puts the curb ahead. The rider accepts, tying up van 2 until 08:16:25.
3. Jump to **request 34**. Thompson’s fleet can no longer reach this rider within 12 minutes. Switch between policies to compare their remaining options.

Each policy gets the same requests and its own fleet. The replay shows one shift per condition, using seed 0. Each rider receives at most one offer per policy.

## Who gets a ride?

Across 20 rainy shifts, Thompson sampling served **77 more riders** than greedy dispatch. Mean wait for served riders rose by **3.51 minutes**. The curb pickups also kept vans busy longer, leaving 82 requests without an offer.

| Policy in rain | Served out of 800 | Declined | No offer | Mean wait |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 390 | 410 | 0 | 3.42 min |
| LinUCB | 463 | 250 | 87 | 7.43 min |
| Thompson sampling | 467 | 251 | 82 | 6.93 min |

**Change only the weather.** The same 40 requests arrive in the same order in each pair of dry and rainy shifts. In rain, Thompson served more riders than greedy in 18 of 20 shifts. In dry rush hour it did so in 8 of 20.

<img src="docs/dispatch/pairs.svg" width="100%" alt="Each dot compares one pair of shifts. In dry weather Thompson served more riders in 8 shifts, the same in 5 and fewer in 7. In rain it served more in 18 shifts, the same in one and fewer in one.">

The model makes walking less attractive in rain. Changing that assumption can change the result. [Inspect all 180 shifts](docs/dispatch/shifts.csv), including off-peak service.

## Run the experiment

The example uses Python 3.11 and the standard library. Run these commands from a terminal.

```bash
git clone https://github.com/amodevinc/DRT-Research.git
cd DRT-Research
python3 -m scripts.dispatch_demo --check
python3 -m unittest discover -s tests
```

The first Python command runs 6,240 dispatch decisions and checks the saved results, chart and replay data. To try a different penalty for walking in rain, edit `walking_cost` in [accepts](scripts/dispatch_demo.py) and run `python3 -m scripts.dispatch_demo` without flags. It prints the comparison and leaves the saved example intact.

<details>
<summary><strong>How the policies learn</strong></summary>

**Greedy** chooses the earliest feasible pickup. A tie goes to the shorter drive.

**LinUCB** and **Thompson sampling** learn separate linear models for the shared stop and the curb. The inputs are a constant, pickup time divided by 720 seconds, walk time divided by 160 seconds, luggage and rain. Each model starts with an identity matrix and zero reward history. Only the chosen model updates, with 1 for acceptance or 0 for refusal. No offer means no feedback.

Both policies start with the estimated reward and subtract a driving cost of `0.25 × drive_seconds / 420`. LinUCB adds 0.4 times the uncertainty. Thompson sampling adds a zero-mean Gaussian draw with a standard deviation of 0.4 times the uncertainty. The highest score wins. The scores in the replay are from before the response.

The policies learn from acceptance. They have no direct reward for serving a future rider. [See the implementation](scripts/dispatch_demo.py) and [decision tests](tests/test_dispatch_demo.py).

</details>

<details>
<summary><strong>How the simulation measures service</strong></summary>

There are 20 seeds, three policies and three conditions. Each shift starts with fresh models and three vans at a station. Requests arrive over 75 minutes. Rush hour and rain have 40 requests each. Off-peak has 24. Each policy faces the same hidden random draw per rider for a given seed and condition.

The earliest available van drives 30 seconds per block along the main road and 75 seconds per block on side streets. Walking takes 80 seconds per block. The pickup time is the later of the rider’s arrival and the van’s arrival. Options over 12 minutes drop out.

For times in minutes, the probability of accepting is `sigmoid(3 − 0.19 × wait − (0.32 + 0.65 × rain + 0.90 × luggage) × walk)`. These coefficients are assumptions. Each accepted trip reserves one van for pickup, 30 seconds of boarding and the drive back to the station. Trips can finish after the last arrival. There is no pooling, cancellation or second offer.

Service rate counts accepted trips divided by all requests. Mean wait divides total seconds from request to pickup by accepted trips, then converts to minutes. Served riders can differ across policies.

</details>

## The research platform

In the [original study](https://alainmorris.com/projects/drt-mobility-simulation), LinUCB reduced wait relative to greedy dispatch and Thompson sampling improved service rate the most. In this smaller experiment greedy has the shortest mean wait in all three conditions. The simplified network, pickup choices and acceptance rules make this a different test. The historical run records are outside this example.

The full simulator supports network routing, vehicle assignment and replicated studies. Follow a request through the [orchestrator](drt_sim/core/simulation/orchestrator.py), [route insertion](drt_sim/algorithms/matching/assignment/insertion.py) and [state manager](drt_sim/core/state/manager.py), or read the [platform guide](docs/platform.md) for study configuration, MLflow and post-analysis.
