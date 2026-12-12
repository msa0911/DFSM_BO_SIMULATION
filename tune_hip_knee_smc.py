"""Independent hip/knee SMC tuning. Run: py tune_hip_knee_smc.py --help

Requires numpy, scipy, scikit-learn and the adjacent bo_range_tuner.py.
K throughout the tuner is the input-side gain k_u (V). The equivalent gain
inside the manuscript's 1/beta brackets is beta*k_u. phi is in deg/s^2.
Only the offline fixed-pair SMC is tested. Fuzzy scheduling is a later test.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import cont2discrete
from threadpoolctl import threadpool_limits

from bo_range_tuner import tune_ranges

# Table 2: numerator and descending denominator coefficients.
PLANTS = {
    "hip": (26.459, (0.002, 0.237, 1.607, 4.661)),
    "knee": (25.991, (0.002, 0.065, 0.566, 1.733)),
}
# Four-harmonic fit to participant WBDS01, comfortable overground walking.
# Angles in degrees. Hip flexion positive; knee flexion negative.
GAIT = {
    "hip":  (21.512, 19.001, -3.136, -2.851, -1.094,
             -0.608,  1.993, -0.468, -0.123),
    "knee": (-23.336, 1.033, 24.393, 17.376, -5.320,
              2.236, -5.523,  2.016, -0.929),
}
DT, DURATION = 0.001, 20.0
LAMBDA1, LAMBDA2 = 625.0, 50.0


def reference(joint, time):
    """Reference angle and its first three analytic time derivatives."""
    coeff = GAIT[joint]
    ref = np.zeros((len(time), 4))
    ref[:, 0] = coeff[0]
    for h in range(1, 5):
        freq = 2 * np.pi * h / 2.5
        for order in range(4):
            phase = freq*time + order*np.pi/2
            ref[:, order] += freq**order * (
                coeff[2*h-1]*np.cos(phase) + coeff[2*h]*np.sin(phase))
    return ref


class JointTrial:
    """Exact zero-order-hold plant update, sampled controller and load."""
    def __init__(self, joint, training):
        numerator, (a3, a2, a1, a0) = PLANTS[joint]
        self.alpha = a0/a3, a1/a3, a2/a3
        self.beta = numerator/a3
        A = [[0, 1, 0], [0, 0, 1], [-v for v in self.alpha]]
        B = [[0], [0], [self.beta]]
        ad, bd, *_ = cont2discrete((np.array(A), np.array(B), np.eye(1, 3), np.zeros((1, 1))), DT)
        self.ad, self.bd = ad.ravel().tolist(), bd.ravel().tolist()
        time = np.arange(round(DURATION/DT))*DT
        ref = reference(joint, time)
        self.initial = ref[0, :3].tolist()
        seed = 1 if training else 7
        noise = np.random.default_rng(seed).normal(size=(len(time), 3))*[0.02, 0.5, 10]
        if training:
            step, oscillation, frequency = (6, 8), (12, 16), 5
            self.resistance, self.deadband = 0.01, 20
        else:
            step, oscillation, frequency = (4, 7), (10, 15), 6
            self.resistance, self.deadband = 0.015, 15
        load = 0.8*((time >= step[0]) & (time < step[1]))
        load += 0.3*np.sin(2*np.pi*frequency*time)*(
            (time >= oscillation[0]) & (time < oscillation[1]))
        self.samples = np.column_stack((ref, noise, load)).tolist()

    def evaluate(self, k, phi, *, scheduler=None, trace=None):
        angle, velocity, accel = self.initial
        a0, a1, a2 = self.alpha
        m00,m01,m02,m10,m11,m12,m20,m21,m22 = self.ad
        b0,b1,b2 = self.bd
        squared_error = variation = 0.0
        previous = None
        for r, dr, ddr, jerk, n0, n1, n2, external in self.samples:
            q, dq, ddq = angle+n0, velocity+n1, accel+n2
            e, de, dde = r-q, dr-dq, ddr-ddq
            surface = dde + LAMBDA2*de + LAMBDA1*e
            nominal = jerk + a2*ddq + a1*dq + a0*q + LAMBDA2*dde + LAMBDA1*de
            if scheduler is not None:
                k, phi = scheduler(surface, e)
            command = nominal/self.beta + k*max(-1., min(1., surface/phi))
            applied = max(-12., min(12., command))
            if trace is not None:
                trace.append((len(trace)*DT, r, angle, r-angle, k, phi, applied))
            squared_error += (r-angle)**2
            if previous is not None:
                variation += abs(applied-previous)
            previous = applied
            resist = self.resistance*max(abs(velocity)-self.deadband, 0.)
            plant_input = applied + external - math.copysign(resist, velocity)
            angle, velocity, accel = (
                m00*angle+m01*velocity+m02*accel+b0*plant_input,
                m10*angle+m11*velocity+m12*accel+b1*plant_input,
                m20*angle+m21*velocity+m22*accel+b2*plant_input)
        return {"rmse_deg": math.sqrt(squared_error/len(self.samples)),
                "input_variation_V_s": variation/DURATION}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hip-rmse", type=float, default=0.0467794,
                        help="Training RMSE ceiling in degrees (default: manuscript target)")
    parser.add_argument("--knee-rmse", type=float, default=0.0724734,
                        help="Training RMSE ceiling in degrees (default: manuscript target)")
    parser.add_argument("--tv-limit", type=float, help="Optional input-variation ceiling in V/s")
    parser.add_argument("--method", choices=["bo", "full-grid"], default="bo",
                        help="Adaptive search or exhaustive verification (default: bo)")
    parser.add_argument("--grid", choices=["refined", "refined-375", "original"], default="refined",
                        help="Refined phi grid: 200..900 or 375..900 by 25; original: 375..2750")
    parser.add_argument("--budget", type=int, help="Maximum BO training pairs per joint (default: 60)")
    parser.add_argument("--output", type=Path, help="JSON output path (default includes method and grid)")
    args = parser.parse_args()
    if args.method == "full-grid" and args.budget is not None:
        parser.error("--budget applies only to --method bo")
    if args.grid == "original":
        gains, widths = np.linspace(1.25, 8, 17), np.linspace(375, 2750, 25)
    else:
        gains = np.linspace(1.25, 8, 19)
        widths = np.arange(375 if args.grid == "refined-375" else 200, 901, 25)
    output = args.output or Path(f"smc_{args.method}_{args.grid}.json")
    budget = 60 if args.budget is None else args.budget
    result = {}
    for joint, rmse in (("hip",args.hip_rmse), ("knee",args.knee_rmse)):
        train = JointTrial(joint, training=True)
        limits = {"rmse_deg": rmse}
        if args.tv_limit is not None:
            limits["input_variation_V_s"] = args.tv_limit
        with threadpool_limits(limits=1):
            run = tune_ranges(train.evaluate, gains, widths, limits, budget=budget,
                              full_grid=args.method == "full-grid")
        best = run["best_tested"]
        held_out = JointTrial(joint, training=False).evaluate(best["K"], best["phi"])
        result[joint] = dict(method=args.method, grid=args.grid, limits=limits, beta=train.beta,
                             best_gain_inside_brackets=train.beta*best["K"],
                             held_out_best_fixed=held_out, **run)
        print(joint, "tested pairs:", len(run["trials"]), "best fixed pair:", best,
              "ranges:", run["ranges"], "held-out:", held_out, flush=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("Results saved to", output.resolve())


if __name__ == "__main__":
    main()
