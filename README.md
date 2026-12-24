# Constrained control of batteries on a low-voltage feeder, and model reduction of a multi-machine system

Two small studies on safe learning-based control of grid assets. Part A compares a constrained reinforcement-learning controller (PPO with a Lagrange multiplier, and PPO with a fixed reward penalty) against model-predictive controllers and simple rules on a benchmark low-voltage feeder with exact power flow. Part B builds the linearised classical model of a multi-machine power system, checks it against the nonlinear model and reduces it by balanced truncation. A research study with stylised device stocks and no field data.

## Part A: batteries and PV reactive power on a SimBench feeder

**Question.** A feeder with rooftop PV, home batteries and uncontrolled EV charging must stay inside voltage (0.95 to 1.05 p.u.) and branch loading limits. Which controller keeps the limits at what cost, and how does it behave in situations it was not trained on?

**Set-up.** SimBench feeder `1-LV-rural3--2-no_sw` (128 buses). Load and PV shapes are SimBench profiles of one year; the device stock is assumed (PV 5 times the benchmark, batteries of 2 hours at 50% of the PV power at the same bus, 70% of connections with a wallbox, heat pumps; total battery power 0.39 MW, PV 0.78 MW, peak load 0.53 MW) so that the feeder is congested on some days. Prices are German day-ahead prices of 2025 (SMARD, Bundesnetzagentur, CC BY 4.0); the feeder and profiles come from SimBench (ODbL). Batteries are controlled in six groups of buses (battery power and PV reactive power per group, 12 actions per hour). An episode is one day of 24 steps; every step runs an exact backward-forward power flow, which agrees with pandapower to 6.8e-6 p.u. on 30 random injections (`results/power_flow_check.json`).

Controllers, all with the same action space:
- **ideal**: linear programme over the day with the true PV, the true load and the true transformer rating (LinDistFlow voltage model, branch loading and transformer limits); a reference, not a controller.
- **det, robust, stoch**: the same programme re-solved every hour from a PV forecast with a daily error factor (log-normal, sigma 0.25 assumed) and hourly noise (10%): deterministic, with a Bertsimas-Sim style margin on the voltage constraints, and with 8 scenarios.
- **droop**: a voltage-droop rule; **idle**: no control.
- **PPO-Lagrangian** (cost limit 0.3 per day) and **PPO-penalty** (fixed penalty): 400 iterations of 16 episodes on 341 days, three seeds each; the 24 test days are the 7th and 21st of every month.

Evaluation: the 24 test days as they are (nominal) and 120 episodes with disturbances that were not in training: a load jump on part of the buses, the transformer derated to 70% (a stand-in for the loss of a parallel unit), PV growth of 50% (disturbed). Planners and agents do not know the derating; the ideal plan does.

**Results** (`results/summary_controllers.csv`, mean over episodes; the agents' cost and violations are averaged over the three seeds; violation step = an hour with a voltage excursion above 1e-4 p.u. or a branch loading above 100.5%).

| controller | cost over ideal, nominal (EUR/day) | violation steps per day, nominal | violation steps per day, disturbed | time per step |
|---|---|---|---|---|
| ideal | 0 | 0.08 | 0.84 | 0.86 s |
| det | +0.7 | 0.46 | 4.45 | 0.82 s |
| robust | +0.7 | 0.92 | 4.78 | 0.85 s |
| stoch | +0.7 | 1.12 | 5.06 | 1.04 s |
| droop | +82.6 | 3.38 | 5.38 | 0.1 ms |
| idle | +69.8 | 2.79 | 4.53 | 0.05 ms |
| PPO-Lagrangian | +53.2 | 0.25 | 1.99 | 1 ms |
| PPO-penalty | +34.4 | 0.53 | 2.60 | 1 ms |

1. The model-predictive controllers are within 1.4% of the ideal cost (the ideal plan costs 48.96 EUR/day on the test days) but still violate on 33 to 50% of the nominal days because of the PV forecast error.
2. The trained agents violate least on the nominal days (0.25 and 0.53 steps per day) and cost 34 to 53 EUR/day more than the ideal plan. The Lagrangian agent trades more cost for fewer violations than the penalty agent. Seeds differ: cost 96 to 110 (Lagrangian) and 82 to 86 (penalty) EUR/day on the nominal days.
3. Under the disturbances the agents violate 2.0 and 2.6 steps per day against 4.5 to 5.1 for the planners. The comparison is not like for like: the planners assume the nominal transformer rating and the agents were trained to hold wide margins, which also pays off under the derating. The agents do not learn to avoid violations completely.
4. The Bertsimas-Sim margin did not reduce violations in this set-up, and the droop rule is not better than no control. A tuned margin or a better rule may.
5. The Lagrange multiplier kept rising and the constraint cost of 0.3 per day was not reached in training (about 1.3 to 1.6 over the last 30 iterations), so the Lagrangian agent is not a guarantee of constraint satisfaction.
6. Computing time: 0.8 to 1.1 s per step for the programmes (HiGHS, one core) against about 1 ms for the network; measured on a shared machine.

![controllers](figures/controllers.png)

## Part B: linearised multi-machine model and balanced truncation

**Question.** How many states are needed to keep the dominant electromechanical behaviour of a multi-machine system, and what does the reduction cost in accuracy?

**Method.** Classical model (constant voltage behind the transient reactance, constant-impedance loads) built from a pandapower case, reduced onto the machine nodes, linearised at the operating point and compared with the nonlinear swing equations; balanced truncation with controllability and observability Gramians (`scipy.linalg`); H-infinity error from a frequency grid; the Hankel-singular-value bound is checked. Cases: the WSCC three-machine nine-bus system (H = 23.64, 6.4 and 3.01 s and Xd' = 0.0608, 0.1198 and 0.1813 p.u. as commonly tabulated; typed from the literature, not re-checked against the original source here), the New England 39-bus network and the IEEE 118-bus network with assumed machine data (inertia 3 to 8 s drawn at random, transient reactance 0.3 p.u. on an assumed rating, damping 2 p.u. assumed for all).

**Results** (`results/model_reduction.csv`, `hankel_singular_values.csv`, `part_b.json`).
1. The nine-bus model has two oscillatory modes at 1.33 and 2.07 Hz (damping ratios 0.8% and 1.1% with the assumed damping) and one slow real mode; its eigenvalues agree with the numerical Jacobian of the nonlinear model, and the linear step response follows the nonlinear one within 5% of its peak for a 0.01 p.u. step (tests).
2. Keeping three of five states reproduces the speed response to a step in mechanical power within 0.4% of the peak (RMSE); keeping two (dropping the slow mode) or four (splitting a pair of almost equal Hankel singular values, 0.0779 and 0.0777) gives errors of 70% and 29%: the number of states to keep should not cut a pair.
3. For 19 states (39-bus) and 107 states (118-bus, assumed data) the H-infinity error of the reduced model on a frequency grid stays below the bound of twice the sum of the discarded singular values; the 107-state model reduced to 30 states has a step-response error of 3.2% of the peak, to 10 states 59%.
4. Simulating 400 step inputs at once takes 4.3 to 14.6 times less time with the reduced model at 30 to 10 states of the 118-bus case (about 3 times for the 39-bus case at 4 states); timings from a loaded machine, to be read as orders of magnitude.

![model reduction](figures/model_reduction.png)

## Limits

- The feeder stock, forecast-error model and costs are assumptions; the prices are real but the revenue is a simplified energy cost (import at the day-ahead price, battery wear, end-of-day energy bought back).
- One feeder, one year of profiles, three seeds per learning algorithm and 24 test days: differences of a few EUR/day between planners are within noise (standard errors in the csv).
- The LP planners use the LinDistFlow voltage approximation and active power only for branch limits; apparent power can exceed a limit when reactive flow is large.
- No hardware, no real-time implementation and no stability or safety guarantee for the learned controller; the violation counts are statistics over the test episodes.
- Part B uses the classical model without governors, exciters or network dynamics; for the 39-bus and 118-bus networks the machine data are assumptions, so only the reduction method, not the dynamics of those systems, is studied. The link between Parts A and B is not built.

## Reproduce

```
pip install -e ".[test]"
python scripts/01_build_days.py      # needs simbench; writes data/days.npz (already in the repository)
python scripts/03_check_power_flow.py
python scripts/02_train.py lag 0 400 # also lag 1 2, pen 0 1 2; about one hour each on a shared core
python scripts/05_evaluate.py 5      # 24 nominal days and 120 disturbed episodes per controller
python scripts/06_summary.py
python scripts/04_part_b_reduction.py
pytest
```

Code: MIT licence. Data keep the licences of their sources.
