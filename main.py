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
    # the script on the head node without loading torch/sbi.
    import torch
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn
    from sbi.utils import BoxUniform

    cfg = ctx.config

    # Also seed torch (seeding_function only handles random/numpy)
    torch.manual_seed(cfg.seed)

    # --- Prior ---
    dim = cfg.simulator.dim
    prior = BoxUniform(
        low=torch.full((dim,), cfg.prior.low),
        high=torch.full((dim,), cfg.prior.high),
    )

    # --- Simulator ---
    # Linear Gaussian: x = theta + 1.0 + noise
    # Analytically, the posterior given x_obs is:
    #   N(x_obs - 1.0, noise_std^2 * I) truncated to the prior support
    # For x_obs well inside the prior bounds, truncation has negligible effect.
    noise_std = cfg.simulator.noise_std

    def simulator(theta):
        return theta + 1.0 + noise_std * torch.randn_like(theta)

    # --- Simulate training data ---
    theta = prior.sample((cfg.num_simulations,))
    x = simulator(theta)

    # --- Build neural density estimator ---
    density_estimator = posterior_nn(
        model=cfg.model.density_estimator,
        hidden_features=cfg.model.hidden_features,
        num_transforms=cfg.model.num_transforms,
    )

    # --- Train NPE ---
    inference = NPE(prior=prior, density_estimator=density_estimator)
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

    # --- Evaluate posterior ---
    x_obs = torch.tensor(cfg.eval.x_obs, dtype=torch.float32)
    samples = posterior.sample(
        (cfg.eval.num_posterior_samples,), x=x_obs
    )
    posterior_mean = samples.mean(dim=0)

    # Analytical ground truth: posterior mean ≈ x_obs - 1.0
    true_mean = x_obs - 1.0
    mean_error = float((posterior_mean - true_mean).norm())
    posterior_std = float(samples.std(dim=0).mean())

    ctx.logger.log_metrics(
        {
            "posterior_mean_error": mean_error,
            "posterior_std": posterior_std,
        },
        log_name="eval",
    )

    # --- Save checkpoint ---
    ctx.logger.log_checkpoint(posterior, log_name="posterior")

    print(f"Posterior mean error: {mean_error:.4f}")
    print(f"Posterior std (avg):  {posterior_std:.4f}")


if __name__ == "__main__":
    main()
