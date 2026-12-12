"""Independent Bayesian level-set tuner for two fuzzy output intervals.

Install numpy and scikit-learn. Call tune_ranges once per joint.
The callback simulate(k, phi) runs the user's closed-loop training cases
with a fixed gain and thickness. Return a dict of worst-case metrics
across those cases, e.g. {"rmse_deg": worst_rmse}. Supply a positive
upper limit in the same units for each returned metric used in scoring.
"""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern


def _largest_rectangle(mask, gains, widths):
    """Find the maximum physical area with every enclosed grid node accepted."""
    best, best_area = None, 0.0
    for left in range(len(gains) - 1):
        columns = mask[left].copy()
        for right in range(left + 1, len(gains)):
            columns &= mask[right]
            edges = np.flatnonzero(np.diff(np.r_[False, columns, False]))
            for bottom, stop in edges.reshape(-1, 2):
                top = stop - 1
                area = (gains[right] - gains[left]) * (widths[top] - widths[bottom])
                if area > best_area:
                    best_area = area
                    best = (left, right, bottom, top)
    return best


def tune_ranges(simulate, gains, widths, limits, *, budget=60, beta=2.0, full_grid=False):
    """Return measured ranges, best tested point, stopping reason and trial log.

    gains and widths must be strictly increasing positive grids chosen for
    the plant. full_grid=True measures every pair instead of running BO.
    For BO, budget includes confirmation runs. Use a repeatable simulator
    (same trajectories and noise realizations for every candidate).
    """
    gains, widths = (np.asarray(axis, dtype=float) for axis in (gains, widths))
    for axis in (gains, widths):
        if (axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all()
                or np.any(axis <= 0) or np.any(np.diff(axis) <= 0)):
            raise ValueError("Each grid must be positive, finite and strictly increasing.")
    if not limits or any(not np.isfinite(v) or v <= 0 for v in limits.values()):
        raise ValueError("Supply at least one positive finite performance limit.")
    if not np.isfinite(beta) or beta <= 0 or not isinstance(budget, int) or budget < 4:
        raise ValueError("Use beta > 0 and an integer budget of at least four trials.")

    shape = (len(gains), len(widths))
    grid = np.array([(k, phi) for k in gains for phi in widths])
    coordinates = (grid - grid.min(axis=0)) / np.ptp(grid, axis=0)
    scores = np.full(len(grid), np.nan)
    history = []

    def measure(index):
        k, phi = map(float, grid[index])
        response = simulate(k, phi)
        metrics = {name: float(response[name]) for name in limits}
        if any(not np.isfinite(v) or v < 0 for v in metrics.values()):
            raise ValueError(f"Invalid performance measurement at K={k}, phi={phi}.")
        score = max(metrics[name] / limit for name, limit in limits.items())
        scores[index] = score
        history.append(dict(K=k, phi=phi, metrics=metrics, score=score))

    initial = range(len(grid)) if full_grid else (0, shape[1]-1, len(grid)-shape[1], len(grid)-1)
    for index in initial:
        measure(index)
    center = (shape[0]//2)*shape[1] + shape[1]//2
    if len(history) < budget and np.isnan(scores[center]):
        measure(center)

    reason = "grid exhausted" if full_grid else "budget reached"
    while not full_grid and len(history) < budget:
        seen = np.isfinite(scores)
        if seen.all():
            reason = "grid exhausted"
            break
        gp = GaussianProcessRegressor(kernel=Matern(length_scale=0.25, nu=2.5),
                                      optimizer=None, normalize_y=True, alpha=1e-8)
        gp.fit(coordinates[seen], scores[seen])
        mean, std = gp.predict(coordinates, return_std=True)
        lower, upper = mean - beta*std, mean + beta*std
        candidates = (~seen) & (lower <= 1) & (upper > 1)
        possible = np.where(seen, scores <= 1, upper <= 1)
        rectangle = _largest_rectangle(possible.reshape(shape), gains, widths)
        if candidates.any() and (len(history) < budget // 2 or rectangle is None):
            ambiguity = np.minimum(1-lower, upper-1)
            measure(int(np.argmax(np.where(candidates, ambiguity, -np.inf))))
            continue

        # Use the remaining evaluations to confirm a contiguous block of passes.
        if rectangle is None:
            reason = "no remaining candidate rectangle"
            break
        left, right, bottom, top = rectangle
        inside = np.zeros(shape, dtype=bool)
        inside[left:right+1, bottom:top+1] = True
        unchecked = inside.ravel() & ~seen
        if not unchecked.any():
            reason = "candidate rectangle confirmed"
            break
        center_xy = (coordinates[left*shape[1]+bottom] + coordinates[right*shape[1]+top])/2
        distance = np.sum((coordinates-center_xy)**2, axis=1)
        measure(int(np.argmin(np.where(unchecked, distance, np.inf))))

    rectangle = _largest_rectangle((scores <= 1).reshape(shape), gains, widths)
    ranges = None
    if rectangle is not None:
        left, right, bottom, top = rectangle
        ranges = dict(K_min=float(gains[left]), K_max=float(gains[right]),
                      phi_min=float(widths[bottom]), phi_max=float(widths[top]))
    return dict(ranges=ranges, best_tested=min(history, key=lambda r: r["score"]),
                stopping_reason=reason, trials=history)
