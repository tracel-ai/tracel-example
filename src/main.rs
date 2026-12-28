#![recursion_limit = "256"]

use std::process::ExitCode;

use burn::{backend::wgpu::WgpuDevice, tensor::Device};
use tracel::{
    Target,
    runtime::{BoxError, Job, Jobs},
};
use tracel_example::training::{self, MnistTrainingConfig};

/// Trains the model in an experiment, which records the job's input as its arguments.
fn mnist(config: MnistTrainingConfig) -> Result<(), BoxError> {
    let experiments = Target::from_env()?.experiments()?;
    experiments.run("mnist", |experiment| {
        training::run(
            experiment,
            config,
            vec![Device::autodiff(WgpuDevice::default().into())],
        )
    })
}

fn main() -> ExitCode {
    Jobs::new()
        .version(env!("CARGO_PKG_VERSION"))
        .job(
            "mnist",
            Job::new(mnist)
                .with_description("Train an MNIST classifier")
                .with_default(MnistTrainingConfig::small()),
        )
        .default_job("mnist")
        .run()
}
