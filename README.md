# Rusty Snake

A [Battlesnake](https://play.battlesnake.com/) AI written in Rust, featuring parallel Monte Carlo Tree Search (MCTS), an optional neural-network evaluator trained via self-play using [Candle](https://github.com/huggingface/candle), a multi-snake Minimax engine with flood-fill heuristics, and a WebAssembly board visualizer.

## Workspace Structure

This repository is organized as a Cargo workspace with four crates:

- **`lib` (`snake_lib`)** — Core Battlesnake models, board simulation, flood-fill, Minimax engine, parallel multi-tree MCTS engine, Candle neural network (`CommonModel`), self-play RL trainer/benchmarking, and JSON test scenarios (`lib/scenarios/`).
- **`server` (`snake_server`)** — [Rocket](https://rocket.rs/) HTTP server implementing the Battlesnake API v1.
- **`trainer` (`snake_trainer`)** — CLI tool for training the neural network via self-play and benchmarking it against random-rollout MCTS.
- **`battler` (`battler`)** — [Yew](https://yew.rs/) (CSR/WebAssembly) web UI for rendering board scenarios and configuring snake endpoints.

## AI Engines

### Monte Carlo Tree Search (`monte_carlo`, default)

Runs multiple search trees in parallel (`Multitree` via Rayon) and aggregates root move scores within a configured iteration count and wall-clock time budget. Supports two leaf/rollout evaluators:

- **`random` (default)** — Random rollout evaluator (`RREvaulator`).
- **`neural`** — Convolutional policy/value network (`NNEvaulator`) built with `candle-core` and `candle-nn`:
  - **Inputs**: A 6-channel `13×13` padded board grid (your body, your head, enemy bodies, enemy heads, food, walls) plus 4 normalized scalar features (your length/health and strongest opponent length/health).
  - **Outputs**: Policy logits over `[UP, DOWN, LEFT, RIGHT]` and a scalar value estimate in `[-1, 1]`.

### Minimax (`mini_max`)

Depth-limited multi-snake search with top-level parallel branching and a heuristic combining BFS flood-fill reachable space and snake length.

## Getting Started

### Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) toolchain (Rust 1.95+ recommended, matching the `Dockerfile`)
- *(Optional, for `battler`)* [Trunk](https://trunkrs.dev/) and the `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`)

### Running the Battlesnake Server

```bash
cargo run --release --package snake_server
```

The server listens on `0.0.0.0:8080` by default (configured in `Rocket.toml`, or overridden via `PORT`). Configuration can also be provided through a `.env` file in the working directory.

#### Hardware Acceleration Features

`snake_lib`, `snake_server`, and `snake_trainer` support optional Candle acceleration backends:

```bash
# Apple Silicon (Metal)
cargo run --release --package snake_server --features metal

# macOS Accelerate
cargo run --release --package snake_server --features accelerate

# NVIDIA CUDA
cargo run --release --package snake_server --features cuda
```

### API Endpoints

| Method | Path     | Description                                       |
| ------ | -------- | ------------------------------------------------- |
| `GET`  | `/`      | Returns Battlesnake metadata (API v1, appearance) |
| `POST` | `/start` | Called when a game starts                         |
| `POST` | `/move`  | Computes and returns the next move                |
| `POST` | `/end`   | Called when a game ends                           |

## Configuration

Configure the server and trainer via environment variables (or a `.env` file):

| Variable                 | Default                        | Description                                                      |
| ------------------------ | ------------------------------ | ---------------------------------------------------------------- |
| `PORT`                   | `8080`                         | HTTP port (overrides `Rocket.toml`)                              |
| `RUST_LOG`               | `info`                         | Log level for `env_logger`                                       |
| `ENGINE`                 | `monte_carlo`                  | Search engine: `monte_carlo` or `mini_max`                       |
| `MONTE_CARLO_ITERATIONS` | `6000`                         | Maximum MCTS iterations per tree                                 |
| `MONTE_CARLO_MAX_DURATION` | `400`                        | Maximum MCTS search duration in milliseconds                     |
| `MONTE_CARLO_EVALUATOR`  | `random`                       | MCTS evaluator: `random` or `neural`                             |
| `NUM_TREES`              | `10`                           | Number of parallel MCTS trees in `Multitree`                     |
| `MODEL_PATH`             | `./data/models/basic.safetensor` | Path to `.safetensor` weights when using the `neural` evaluator |
| `MINIMAX_DEPTH`          | `11`                           | Search depth for the `mini_max` engine                           |
| `TRAIN_MCTS_ITERATIONS`  | `150`                          | MCTS iterations per move during self-play training               |

## Training & Benchmarking

Use `snake_trainer` to train the neural evaluator through self-play or benchmark it against the baseline random-rollout MCTS agent:

```bash
# Usage: snake_trainer <batch_size> <batches> <run_mode>
# run_mode: "train" | "bench_mark"

# Run self-play training (weights saved to ./data/models/basic.safetensor)
cargo run --release --package snake_trainer -- 16 10 train

# Benchmark the neural MCTS agent against standard MCTS
cargo run --release --package snake_trainer -- 20 1 bench_mark
```

You can also pass `--features metal`, `--features cuda`, or `--features accelerate` to accelerate neural network inference and training.

## Battler UI (WASM)

The `battler` crate provides a local Yew frontend to inspect board scenarios and configure snake URLs:

```bash
cd battler
trunk serve
```

## Testing

The `snake_lib` crate includes unit tests and Battlesnake scenario tests (`lib/scenarios/`):

```bash
cargo test --package snake_lib
```

## Deployment

### Docker

Build and run the server container using the multi-stage `Dockerfile`:

```bash
docker build -t rusty_snake .
docker run -p 8080:8080 -e ENGINE=monte_carlo rusty_snake
```

### Google Cloud Run

`cloudbuild.yaml` defines a Cloud Build pipeline that builds the Docker image, pushes it to Container Registry, and deploys it to Cloud Run (`rustysnake` and `rustysnake-standard` in `us-west2`).
