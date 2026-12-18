# Bayesian range selection for fuzzy sliding-mode control of a lower-limb exoskeleton

Python simulations accompanying *Fuzzy Sliding-Mode Control of Lower-Limb Exoskeletons for People with Motor Disabilities using Bayesian Selection of Gain and Boundary-Layer Ranges*.

The offline search determines how far the switching gain and boundary-layer thickness can vary while meeting a training tracking-error limit. Separate searches are run for the hip and knee. During each simulated gait cycle, two Mamdani fuzzy systems adjust the parameters within the selected ranges. All controller responses are simulated. The measured gait data supply the reference trajectory.

## Run the simulations

Run the following commands from the directory containing the four Python scripts. The measured-gait reference uses Fourier coefficients included in the code.

```sh
python -m pip install numpy scipy scikit-learn threadpoolctl "matplotlib>=3.7"
```

**1. Select the ranges offline.** This command uses the manuscript's refined grid, joint-specific RMSE limits and budget of 200 simulations per joint. The output filename is required by the plotting script.

```sh
python tune_hip_knee_smc.py --method bo --grid refined --budget 200 --output smc_bo_refined_200.json
```

The JSON file records the tested pairs, their training scores, the best tested fixed pair and the selected intervals. To reproduce the exhaustive comparison in Table 5, run the following command separately.

```sh
python tune_hip_knee_smc.py --method full-grid --grid refined --output smc_full-grid_refined.json
```

**2. Run the online fuzzy controller.** The manuscript uses the narrowing rule base for boundary-layer thickness.

```sh
python simulate_online_fuzzy.py --bo smc_bo_refined_200.json --width-rule narrowing
```

The `online_fuzzy_narrowing/` directory contains metrics for fixed SMC, fixed switching gain with fuzzy thickness, and dual fuzzy SMC. It also contains CSV traces for the dual fuzzy controller and a plot of the combined-load response. The separate Table 6 configuration with fixed thickness and fuzzy switching gain has no saved run command in this version.

**3. Generate the figures.**

```sh
python plot_periodic_smc.py
```

The script compares fixed and dual fuzzy control on two periodic references. It writes the measured-gait results to `results/` and the filtered rectified-sinusoid results to `results/rectified_sinusoid/`. Each directory contains `metrics.json` and PDF and PNG figures for trajectory tracking, controller input, parameter adaptation, fuzzification and centroid defuzzification.

## Interpreting the parameters

Each trial lasts 20 s with a 1 ms sample interval. The applied controller voltage is clipped to ±12 V. In the tuner and JSON output, `K` denotes the input-side gain $k_{u,i}$ in volts. The switching gain in the manuscript is $K_i=\beta_i k_{u,i}$, where $\beta_i$ is the joint model's numerator divided by its leading denominator coefficient. The boundary-layer thickness $\phi_i$ is expressed in degrees per second squared.

The reported search used 160 hip trials and 126 knee trials. Exhaustive evaluation of all 551 grid pairs per joint returned the same intervals.

| Joint | Input-side gain (V) | Boundary-layer thickness (deg/s²) |
|---|---:|---:|
| Hip | 4.625–8.000 | 200–425 |
| Knee | 5.750–8.000 | 200–350 |

These values correspond to the degree-based plant implementation in this repository. The angular calibration of the published coefficient set remains an open issue in interpreting the physical gain. The model coefficients are reported by [Amiri and Ramli (2024), Table 3](https://doi.org/10.1016/j.jksuci.2023.101900).

## Files

| File | Purpose |
|---|---|
| `tune_hip_knee_smc.py` | Defines the joint models, reference gait, loads and fixed-parameter SMC trials. Runs the offline searches. |
| `bo_range_tuner.py` | Fits the Gaussian process, selects candidate pairs and extracts the largest rectangle of tested grid points meeting the error limit. |
| `simulate_online_fuzzy.py` | Implements the fuzzy rules, centroid calculation and online controller comparisons. |
| `plot_periodic_smc.py` | Runs the two reference trajectories and generates the figures and summary metrics. |


## Authors and Affiliations

- **Sahbi Boubaker** — Corresponding author  
  Department of Computer & Network Engineering, College of Computer Science and Engineering, University of Jeddah, Jeddah, Saudi Arabia  
  King Salman Center for Disability Research, Riyadh, Saudi Arabia  
  Email: sboubaker@uj.edu.sa

- **Mohammad Soleimani Amiri**  
  Faculty of Artificial Intelligence and Cyber Security, Universiti Teknikal Malaysia Melaka, Melaka, Malaysia

- **Rizauddin Ramli**  
  Department of Mechanical and Manufacturing Engineering, Faculty of Engineering and Built Environment, Universiti Kebangsaan Malaysia, Selangor, Malaysia

- **Habib Dimassi**  
  Laboratory of Automatics, Electrical Systems and Environment (LASEE), Electrical Engineering Department, National Engineers School of Monastir, University of Monastir, Monastir, Tunisia

- **Salim Hadj Said**  
  Laboratory of Automatics, Electrical Systems and Environment (LASEE), Electrical Engineering Department, National Engineers School of Monastir, University of Monastir, Monastir, Tunisia

