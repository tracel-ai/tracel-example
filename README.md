# Tracel example: MNIST

The Burn MNIST example as a Tracel project. It trains a small model and records the training as an
experiment: its metrics, checkpoints, progress and final model.

## Run it

```bash
cargo run --release
```

Without an account, the run is recorded on your machine, under `./runs`.

To record it on the [Console](https://console.tracel.ai/), install the
[Tracel CLI](https://github.com/tracel-ai/tracel-cli), log in, link this folder to a project of
yours, and run the `mnist` job:

```bash
tracel login
tracel link <your-namespace>/<your-project> --create
tracel run mnist
```

The job takes its settings as JSON, merged onto the defaults:

```bash
cargo run --release -- mnist '{"num_epochs": 5}'
```

It trains on the GPU, through `wgpu`.

## Where to look

- [`src/main.rs`](src/main.rs) registers the `mnist` job and runs it in an experiment.
- [`src/training.rs`](src/training.rs) wires Burn's training to the experiment and saves the model.
- [`src/model.rs`](src/model.rs) defines the model, and how it is written to and read from an
  artifact.
- [`src/data.rs`](src/data.rs) prepares the images.
