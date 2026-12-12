"""Sampled dual Mamdani SMC on the independent hip/knee plant. Run with Python.
Outputs metrics, per-sample dual-controller traces, and a held-out response plot.
Dependencies: same as tune_hip_knee_smc.py, plus matplotlib.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tune_hip_knee_smc import DT, JointTrial

# Manuscript Tables 3 and 4. Indices represent VL, L, M, H, VH.
GAIN_RULES = np.array([[4,4,3,2,1],[4,3,2,1,2],[3,2,0,2,3],
                       [2,1,2,3,4],[1,2,3,4,4]])
WIDTH_RULES = np.array([[4,4,4,3,3],[3,3,3,2,2],[2,1,0,1,2],
                        [2,2,3,3,3],[3,3,4,4,4]])
INPUT_CENTERS = np.linspace(-1, 1, 5)
Y = np.linspace(0, 1, 101)
OUTPUT_MF = np.maximum(0, 1-4*np.abs(np.linspace(0,1,5)[:,None]-Y))
WEIGHTS = np.ones_like(Y)
WEIGHTS[[0,-1]] = 0.5  # Trapezoid quadrature for the centroid.


def mamdani(x, dx, rules):
    """Triangular sets with endpoint shoulders on the clipped domains."""
    mu = np.maximum(0, 1-2*np.abs(INPUT_CENTERS-np.clip(x,-1,1)))
    dmu = np.maximum(0, 1-2*np.abs(INPUT_CENTERS-np.clip(dx,-1,1)))
    firing = np.minimum(mu[:,None], dmu)
    heights = np.zeros(5)
    np.maximum.at(heights, rules, firing)
    shape = np.minimum(heights[:,None], OUTPUT_MF).max(axis=0)*WEIGHTS
    return float(np.dot(Y,shape)/shape.sum())


class Scheduler:
    def __init__(self, bounds, width_rule, fixed_gain=None):
        self.bounds = bounds
        self.fixed_gain = fixed_gain
        self.rules = 4-WIDTH_RULES if width_rule == "narrowing" else WIDTH_RULES
        self.filtered_s = self.filtered_e = None

    def __call__(self, surface, error):
        if self.filtered_s is None:
            self.filtered_s, self.filtered_e = surface, error
        ds = 50*(surface-self.filtered_s)
        de = 50*(error-self.filtered_e)
        self.filtered_s += DT*ds
        self.filtered_e += DT*de
        b = self.bounds
        k = self.fixed_gain
        if k is None:
            normalized_gain = mamdani(.0512*surface, .0000256*ds, GAIN_RULES)
            k = b["K_min"] + normalized_gain*(b["K_max"]-b["K_min"])
        normalized_width = mamdani(50*error, .05*de, self.rules)
        phi = b["phi_min"] + normalized_width*(b["phi_max"]-b["phi_min"])
        return k, phi


def main():
    from matplotlib.figure import Figure
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bo", type=Path, default=Path(__file__).with_name("smc_bo_refined_200.json"))
    parser.add_argument("--width-rule", choices=["narrowing","widening"], default="narrowing")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    bo = json.loads(args.bo.read_text())
    out = args.out or Path("online_fuzzy_"+args.width_rule)
    out.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(10,9), layout="constrained")
    axes = figure.subplots(5,2,sharex=True)
    report = {"range_source":str(args.bo.resolve()), "width_rule":args.width_rule, "joints":{}}
    for col,joint in enumerate(("hip","knee")):
        b = bo[joint]["ranges"]
        if not b or not (0<b["K_min"]<b["K_max"] and 0<b["phi_min"]<b["phi_max"]):
            raise ValueError(f"{joint}: BO file must contain positive-width K and phi intervals")
        fixed = bo[joint]["best_tested"]
        result = report["joints"][joint] = {"bounds":b}
        for name,training in (("training",True),("combined",False)):
            trial = JointTrial(joint,training)
            case = result[name] = {}
            case["fixed"] = trial.evaluate(fixed["K"],fixed["phi"])
            case["fixed_gain_fuzzy_width"] = trial.evaluate(
                fixed["K"],fixed["phi"],scheduler=Scheduler(b,args.width_rule,fixed["K"]))
            trace = []
            case["dual_fuzzy"] = trial.evaluate(None,None,scheduler=Scheduler(b,args.width_rule),trace=trace)
            data = np.array(trace)
            for index,key in ((4,"K"),(5,"phi")):
                low,high = data[:,index].min(),data[:,index].max()
                assert b[key+"_min"] <= low <= high <= b[key+"_max"]
                case["dual_fuzzy"][key+"_observed"] = [float(low),float(high)]
            np.savetxt(out/f"{joint}_{name}.csv",data,delimiter=",",fmt="%.9g",
                       header="time_s,reference_deg,angle_deg,error_deg,input_gain_V,phi_deg_s2,applied_input_V",comments="")
            if not training:
                t = data[:,0]
                axes[0,col].plot(t,data[:,2],label="Simulated")
                axes[0,col].plot(t,data[:,1],"--",lw=1,label="Reference")
                axes[0,col].legend(fontsize=8)
                axes[0,col].set_title(joint.capitalize())
                for row,index in enumerate((3,4,5,6),1):
                    axes[row,col].plot(t,data[:,index],lw=.6)
                axes[-1,col].set_xlabel("Time (s)")
                print(joint, json.dumps(case))
    for ax,label in zip(axes[:,0],("Angle (deg)","Error (deg)","Gain (V)","Thickness (deg/s²)","Input (V)")):
        ax.set_ylabel(label)
    figure.savefig(out/"combined_response.png",dpi=150)
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("Saved",out.resolve())


if __name__ == "__main__":
    main()
