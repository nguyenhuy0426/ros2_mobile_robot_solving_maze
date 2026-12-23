# Neural LiDAR Maze Navigation for ROS 2 and Gazebo

[Results](#current-release) · [Scope](#scope) · [Setup](#setup) ·
[Run](#run-one-visible-gazebo-evaluation) · [Train](#train-and-promote-a-candidate) · [Tests](#tests) ·
[Classic BFS/DFS solvers](#classic-bfs-and-dfs-solvers) · [Repository layout](#repository-layout)

This repository contains the promoted maze-navigation stack for a four-wheel
robot in ROS 2 Jazzy and Gazebo. The deployed controller combines:

- a neural local policy that maps LiDAR and a local subgoal to wheel commands;
- a known-map global planner for route selection;
- LiDAR scan matching over command odometry for localization;
- a geometric safety filter that can reject unsafe commands.

The neural network produces every motion command. The planner supplies a local
target and the safety layer enforces the no-wall-contact requirement.

## Current release

Only the promoted weights and compact validation evidence are stored in
`hybrid_runs/release_latest/`:

| Model | Architecture | SHA-256 |
|---|---|---|
| `local_policy.pt` | 38 -> 64 -> 64 -> 2 | `987c703af37e394f2886f480eb958a6cd78654a604b946e9966370a871b7cd6a` |
| `tracking_policy.pt` | 42 -> 96 -> 96 -> 2 | `7a405bc7e6ca3a9f3746c94e55977d624370605a627e638aae21e5eb256750db` |

Validation completed through 2026-09-18:

- 13/13 fixed-maze Gazebo episodes passed, covering 12 distinct geometries;
- 90/90 generated-maze episodes passed across 45 distinct geometries, with
  every geometry rerun using a different episode seed;
- 15/15 additional Gazebo stress episodes passed with 1.5 cm Gaussian LiDAR
  noise, 5% ray dropout, +3% linear odometry scale error, -3% angular odometry
  scale error, and up to 0.5 rad initial-yaw variation;
- 20/20 further unseen generated geometries passed under the same sensor and
  odometry stress, spanning 5x5, 6x6, and 7x7 mazes with 0.60-0.80 m cells;
- 1/1 regular hexagonal 7x7 maze passed using the frozen local-policy weight,
  LiDAR scan matching, and live Gazebo contact auditing;
- zero wall contacts and zero geometry collisions were observed in these
  release gates.

The fixed and generated cohorts cover 78 distinct successful geometries in
total (12 fixed, 65 square-grid generated, and one hexagonal-grid maze). The
45-geometry reload cohort was run twice;
the newest 20-geometry cohort used disjoint generation and episode seeds. Its
largest audited pose error was 0.077 m, and 59 inconsistent scan matches were
rejected instead of being applied to the controller pose.

These results show repeatability in Gazebo. They do not prove operation in all
possible mazes or on physical hardware.

## Scope

The current release requires a known maze map. In `scan_match` mode, Gazebo
ground truth is subscribed only to audit goal completion, collisions, and pose
error; it is not used by the controller. Online map construction and SLAM are
the next major milestone and are not implemented in this release.

## How it works

```mermaid
flowchart LR
  GZ[Gazebo robot] -- "36-ray LiDAR" --> SM[Scan matching]
  CMD[Command odometry] --> SM
  MAP[(Known maze map)] --> SM
  MAP --> PLAN[Global planner]
  SM -- pose --> PLAN
  PLAN -- local subgoal --> NET[Neural policy]
  GZ -- LiDAR --> NET
  NET --> SAFE[Safety filter]
  SAFE -- wheel command --> GZ
```

`local_policy.pt` is the default controller. With `--navigation auto`, mazes whose corridors are too narrow for the
default planner fall back to an orientation-aware path that `tracking_policy.pt` follows.

## Setup

Requirements:

- Ubuntu with ROS 2 Jazzy;
- Gazebo Harmonic and `ros_gz_bridge`;
- Python 3.12.

Create a local environment instead of committing one:

```bash
git clone https://github.com/nguyenhuy0426/ros2_mobile_robot_solving_maze.git
cd ros2_mobile_robot_solving_maze
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r rl_training/requirements-hybrid.txt
source /opt/ros/jazzy/setup.bash
```

## Run one visible Gazebo evaluation

```bash
source /opt/ros/jazzy/setup.bash
.venv/bin/python -m rl_training.eval_hybrid_gazebo \
  --maze delta_1 \
  --navigation auto \
  --localization scan_match \
  --gui \
  --keep-open 10 \
  --output hybrid_runs/evaluations/delta_1_gui
```

The command loads the promoted models by default. The generated `result.json`
records the weight hash, termination reason, contact audit, localization mode,
and pose error.

## Run generated holdouts with sensor stress

```bash
source /opt/ros/jazzy/setup.bash
.venv/bin/python -m rl_training.eval_holdouts_gazebo \
  --output hybrid_runs/evaluations/noisy_holdouts \
  --seeds 31001 31002 31003 31004 31005 \
  --workers 4 \
  --yaw-jitter 0.5 \
  --localization scan_match \
  --lidar-noise-std 0.015 \
  --lidar-dropout 0.05 \
  --odom-linear-scale 1.03 \
  --odom-angular-scale 0.97
```

Maze generation and episode randomness use separate seeds. Use `--repeats` and
`--episode-seed-offset` to rerun the same geometry independently.

## Run the hexagonal 7x7 Gazebo maze

```bash
source /opt/ros/jazzy/setup.bash
.venv/bin/python -m rl_training.eval_hybrid_gazebo \
  --hex-holdout-seed 57004 \
  --holdout-size 7 \
  --holdout-cell 0.65 \
  --localization scan_match \
  --gui \
  --keep-open 30 \
  --output hybrid_runs/evaluations/hexagon_7x7_live
```

This is a regular hexagonal tiling with seven cells across and 37 cells in
total. It is generated from its seed and is not part of the training registry.

## Train and promote a candidate

`train_hybrid_multi.py` runs up to four isolated Gazebo workers, collects DAgger
data, trains candidate local and tracking policies, and validates candidates
before selection:

```bash
source /opt/ros/jazzy/setup.bash
.venv/bin/python -m rl_training.train_hybrid_multi \
  --workers 4 \
  --rounds 1 \
  --include-sigma \
  --procedural-train-seeds 41001 41002 41003 41004 \
  --procedural-validation-seeds 42001 42002 42003 42004
```

Training output is intentionally ignored by Git. Copy only a candidate that
passes the fixed, generated, reload, localization, and contact gates into
`hybrid_runs/release_latest/`, then update its manifest and evidence.

## Tests

```bash
source /opt/ros/jazzy/setup.bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -q \
  rl_training/tests/test_{command_odometry,holdout_mazes,holdout_reliability,hybrid_multi,hybrid_navigation,oriented_navigation,sigma_se2}.py
```

The promoted-release suite contains 54 tests; all passed on 2026-12-23 with ROS 2 Jazzy, without starting Gazebo. The complete research suite also
contains tests for older SAC, TD3, and exploration experiments and therefore
requires their optional dependencies.

## Classic BFS and DFS solvers

`classic_algorithm/` holds an earlier, independent solution: a mecanum robot that explores a 5x5 maze it does not know in
advance, using LiDAR to find walls. BFS replans the shortest path on the map known so far; DFS goes deep and backtracks.

```bash
source /opt/ros/jazzy/setup.bash
gz sim classic_algorithm/nhom8_maze.sdf                                          # terminal 1
./classic_algorithm/spawn_robot.sh 1                                             # terminal 2
python3 classic_algorithm/bfs_algorithm_solve_maze.py --ros-args -p robot_id:=1  # terminal 3
```

Replace `bfs` with `dfs` for the other solver. Details (in Vietnamese):
[classic_algorithm/README.md](classic_algorithm/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `rl_training/` | Navigation stack, training, evaluation and tests |
| `hybrid_runs/release_latest/` | Promoted weights, manifest and validation evidence |
| `worlds/` | Gazebo worlds; `maze_defs/` holds the 13 mazes as JSON |
| `mazes_png/` | Source pictures of the mazes |
| `scripts/` | Maze picture decoder, SDF generators, training supervisor |
| `classic_algorithm/` | BFS and DFS solvers |
| `src/my_pkg`, `src/my_interfaces` | Introductory ROS 2 package: publisher, subscriber, service, keyboard teleoperation |
| `one_robot.sdf`, `spawn_robot*.sh` | Robot model and spawn scripts |

The main files of the navigation stack:


```text
rl_training/
  eval_hybrid_gazebo.py       Gazebo controller, contact audit, noisy-sensor stress
  eval_holdouts_gazebo.py     parallel generated-maze evaluation
  holdout_mazes.py            deterministic held-out maze generation
  hybrid_navigation.py        disk-footprint planner, local policy, safety filter
  oriented_navigation.py      orientation-aware tracker for constrained mazes
  train_hybrid_multi.py       multi-worker DAgger and promotion pipeline
  tests/                      deterministic unit and integration tests
worlds/maze_defs/             fixed maze registry
hybrid_runs/release_latest/   promoted weights and compact evidence only
```

## Development history

| Period | Work |
|---|---|
| 03–05/2026 | Robot model, single-maze training, BFS and DFS solvers |
| 08–09/2026 | Maze picture decoder, registry of 13 mazes, exploration policies trained with SAC and TD3, multi-robot training |
| 09/2026 | Hybrid navigator (planner, neural policy, safety filter) promoted as the release |

The exploration experiments (`train_explore*.py`, `sac.py`, `td3.py`) are kept for reference. They are not part of the
release and their training output is not stored here.

## Author and license

Nguyen Nhat Huy. Released under the [Apache License 2.0](LICENSE).
