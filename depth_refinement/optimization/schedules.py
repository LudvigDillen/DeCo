"""Optimization schedules shared by standalone depth refinement and EPO."""


def normal_loss_weight(iteration, iterations, weight, schedule="linear"):
    """Constant weight, or linear decay to 10% over the full planned run."""
    if schedule == "constant":
        return weight
    if schedule != "linear":
        raise ValueError("Normal weight schedule must be 'constant' or 'linear'")
    progress = min(max(iteration / max(iterations - 1, 1), 0.0), 1.0)
    return weight + progress * (0.1 * weight - weight)


def graduated_residual_threshold(iteration, iterations, start, end):
    """Linearly decay over the first half of training, then hold the end cutoff."""
    progress = iteration / max(iterations - 1, 1)
    return start + min(2.0 * progress, 1.0) * (end - start)
