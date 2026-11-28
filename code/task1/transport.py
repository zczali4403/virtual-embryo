"""Exact minibatch coupling and the conditional path between two stages."""
import torch
from scipy.optimize import linear_sum_assignment


def exact_ot_pair(source, destination):
    """Return destinations in the minimum-cost assignment to the source minibatch."""
    if source.shape != destination.shape or source.ndim != 2 or len(source) == 0:
        raise ValueError("OT requires nonempty endpoint minibatches of the same shape")
    with torch.no_grad():
        costs = (
            source.square().sum(1)[:, None]
            + destination.square().sum(1)[None, :]
            - 2 * source @ destination.T
        ).clamp_min(0)
        _, columns = linear_sum_assignment(costs.cpu().numpy())
        order = torch.as_tensor(columns, device=source.device, dtype=torch.long)
    return destination[order]


def conditional_path(source, destination, fraction, start_day, end_day):
    duration = end_day - start_day
    if duration <= 0:
        raise ValueError("End stage must be later than start stage")
    position = (1 - fraction) * source + fraction * destination
    return position, start_day + fraction * duration, (destination - source) / duration
