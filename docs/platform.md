# Running a full DRT study

Use the [dispatch replay](../README.md#run-the-experiment) to compare policies with synthetic requests. This guide covers the larger network simulator. It has its own dependencies, inputs and configuration. The example below varies fleet size.

## What runs where

| Component | Responsibility |
| --- | --- |
| [Study runner](../scripts/run_simulation.py) | Find the YAML study, initialize MLflow and select parameter sets. |
| [Simulation runner](../drt_sim/runners/simulation_runner.py) | Coordinate replications and record metrics. |
| [Orchestrator](../drt_sim/core/simulation/orchestrator.py) | Connect the simulation engine, handlers and state. |
| [Event manager](../drt_sim/core/events/manager.py) | Order events and deliver them to registered handlers. |
| [State manager](../drt_sim/core/state/manager.py) | Track entities and handle snapshots, commits and rollbacks. |
| [Metrics storage](../drt_sim/core/monitoring/metrics/storage.py) | Consolidate replication data for analysis. |

## Local setup

Start in the repository root. Use a dedicated Python environment for full studies. They need geospatial libraries, a compatible routing network, demand inputs and a writable location for MLflow and results. Consult the [SUMO guide](sumo_integration.md) for studies using SUMO.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.run_simulation --help
```

## Configure a study

Start with [fleet_optimization.yaml](../studies/configs/fleet_optimization.yaml). Check that network and demand paths resolve to your own compatible inputs. Verify the tracking URI and artifact path before running. Use local destinations when working with private data.

The runner looks up a study by its YAML `name`, which can differ from the filename. For example, [dispatch_comparison.yaml](../studies/configs/dispatch_comparison.yaml) uses `matching_strategy_comparison`. The three policies in the README run through [dispatch_demo.py](../scripts/dispatch_demo.py) separately.

To define a new experiment, copy the fleet example into `studies/configs/`, give it a unique name and adjust these sections.

- `mlflow` sets the experiment, tracking store and artifact location.
- `execution` and `simulation` control run settings, the time window and seed.
- `base_config` specifies the network, demand, service and algorithms.
- `parameter_sets` names each variation, its overrides and replications. Hold the other inputs fixed to compare a single change.

## Run and inspect

After preparing the inputs, start with one parameter set.

```bash
python -m scripts.run_simulation fleet_optimization -p small_fleet --output-dir studies/results
```

Repeat `-p` or `--parameter-sets` to select several sets. Omitting the option runs all sets. The runner also accepts `--parallel` and `--max-parallel`. Check a sequential run first. The parallel path is experimental.

Look under the output directory for the replication’s archive. Pass a metrics Parquet file as the first positional argument to [post_analysis.py](../scripts/post_analysis.py).

```bash
python -m scripts.post_analysis path/to/metrics.parquet --output-dir studies/dashboards
```

For a new dispatch rule, trace the [request and matching flow](flows/request_matching_dispatch.md), examine the [insertion algorithm](../drt_sim/algorithms/matching/assignment/insertion.py) and add a repeatable test for how the rule changes vehicle availability. Keep results from different scenarios, seeds and policies identifiable.
