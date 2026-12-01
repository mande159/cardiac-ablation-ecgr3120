# Magnetically Steered Cardiac Ablation — ECGR 3120 Course Project

Team: Miles Anders · Instructor: Dr. Soumitra R. Joy · Fall 2026

This project simulates a remote-navigation catheter system from end to end:

coil current → field in the chest → torque on the tip magnet → seating depth → current in tissue → lesion

| Milestone | File | What it does |
|---|---|---|
| M1 Navigation field | `emlab/magnetostatics.py` | Vectorised Biot–Savart for the Helmholtz pair, on-axis closed form, uniformity |
| M2 Steering | `emlab/steering.py` | Force and torque on the tip magnet as an equivalent current loop, torque balance against the shaft |
| M3 Coil budget | `emlab/thermal.py` | Winding resistance, I²R dissipation, temperature rise, force between the coils |
| M4 Electrode in tissue | `emlab/conduction.py` | Axisymmetric finite-volume solution of ∇·(σ∇V) = 0, impedance, power split, lesion proxy |
| M5 System | `scripts/run_all.py` | Chains M2 → seating depth → M4 and sweeps commanded angle and coil field |

## How to run

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q              # 29 acceptance tests, expect "29 passed"
python scripts/run_all.py        # every figure and number in the report, about 1 minute
python scripts/run_all.py --quick   # coarser grids, about 20 seconds
```

`run_all.py` writes:

- `figures/m1_field.png`, `m1_segments.png`: field map, on-axis profile and segment convergence
- `figures/m2_steering.png`: commanded vs achieved angle, torque balance
- `figures/m3_budget.png`: dissipation vs wire size, current density, coil force vs current
- `figures/m4_conduction.png`, `m4_refinement.png`: power density, impedance and lesion vs depth, grid refinement
- `figures/m5_system.png`: seating depth and lesion volume vs commanded angle at 40, 80 and 160 mT
- `results/results.json`: all numbers; `results/console_output.txt`: the printed log

The milestone driver scripts from the starter kit (`scripts/m1…m5`) also run.

## Key results (computed)

| | |
|---|---|
| Helmholtz centre field | 79.6 mT, uniform to 0.047 % over ±50 mm on axis |
| Tip angle at a 60° command, 79.6 mT | 29.8° |
| Dissipation and force, baseline | 1.45 kW per coil, 690 N attraction, 260 K rise uncooled |
| Impedance, hemisphere contact | 63.4 Ω (analytic 61.0 Ω, +3.9 % staircase error at 12 cells per tip radius, first-order convergence) |
| Impedance and power to tissue vs depth | 59 → 68 Ω, 20 % → 75 % |
| Recommendation | 140 mT (4.5 kW per coil, 2.1 kN, water cooling), or halve the shaft stiffness at the baseline field |

Report: https://github.com/user-attachments/files/35710910/Cardiac_Ablation_Report.pdf · Video: https://youtu.be/06c1bBw6rjI

