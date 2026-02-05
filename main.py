import random

import numpy as np
import mlxp


def set_seeds(seed):
    """Set random seeds for reproducibility (lightweight, no torch import)."""
    random.seed(seed)
    np.random.seed(seed)


@mlxp.launch(config_path="configs", seeding_function=set_seeds)
def main(ctx: mlxp.Context) -> None:
    # Heavy imports inside the decorated function so that mlxpsub can parse
    # the script on the head node without loading torch/sbi/sbibm.
    import torch
    import sbibm
    from sbi.inference import NPE, NLE, NRE
    from sbi.neural_nets import posterior_nn, likelihood_nn, classifier_nn

    cfg = ctx.config

    # Also seed torch (seeding_function only handles random/numpy)
    torch.manual_seed(cfg.seed)

    # --- Task: Two Moons ---
    task = sbibm.get_task("two_moons")
    prior = task.get_prior_dist()
    simulator = task.get_simulator()

    # --- Simulate training data ---
    theta = prior.sample((cfg.num_simulations,))
    x = simulator(theta)

    # --- Build neural network ---
    nn_builders = {
        "posterior_nn": posterior_nn,
        "likelihood_nn": likelihood_nn,
        "classifier_nn": classifier_nn,
    }
    nn_builder_fn = nn_builders[cfg.estimator.nn_builder]

    nn_kwargs = {"model": cfg.model.arch, "hidden_features": cfg.model.hidden_features}
    if hasattr(cfg.model, "num_transforms"):
        nn_kwargs["num_transforms"] = cfg.model.num_transforms

    net = nn_builder_fn(**nn_kwargs)

    # --- Build inference object ---
    inference_classes = {"npe": NPE, "nle": NLE, "nre": NRE}
    InferenceClass = inference_classes[cfg.estimator.name]

    if cfg.estimator.name == "nre":
        inference = InferenceClass(prior=prior, classifier=net)
    else:
        inference = InferenceClass(prior=prior, density_estimator=net)

    # --- Train ---
    inference.append_simulations(theta, x)
    density_estimator = inference.train(
        training_batch_size=cfg.training.batch_size,
        stop_after_epochs=cfg.training.stop_after_epochs,
        learning_rate=cfg.optimizer.lr,
    )
    posterior = inference.build_posterior(density_estimator)

    # --- Log training summary ---
    summary = inference.summary
    for epoch_idx, loss in enumerate(summary["training_loss"]):
        ctx.logger.log_metrics(
            {"epoch": epoch_idx, "training_loss": float(loss)},
            log_name="training",
        )

    # --- Save checkpoint ---
    ctx.logger.log_checkpoint(posterior, log_name="posterior")

    final_loss = summary["training_loss"][-1]
    print(f"Training complete. Final loss: {final_loss:.4f}")


if __name__ == "__main__":
    main()
