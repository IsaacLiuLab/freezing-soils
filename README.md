# Heat and water flow in freezing soils

Muchun Liu, Meng Fan and Zhen (Leo) Liu. *Coupled heat and water flow in freezing soils: ice pressure, pore expansion, and phase composition*. Accepted in *Computers and Geotechnics*.

We use a finite volume method to calculate temperature and water content along a soil column. The solver partitions water between liquid and ice. In the rigid column, ice pressure can rise as the pores fill. In the second model, the pore volume expands at a prescribed pressure limit.

## Check the archived results

Run these commands from the repository root with Python 3.11 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python smoke.py
python verify_results.py
python analysis/check_profiles.py
python hpc/sobol_analysis.py --archive
```

The short test advances the wetter Zhou column for 0.25 h on 32 cells. The second script checks the open-column water balance and heave, peak pressure and shallow TDR errors, and rebuilds [Table 3](tables/table3.md) from the error summaries.

The profile check recomputes 25 rows of errors for the two model variants and the published curves. It averages the Mizoguchi predictions over slices and interpolates the Watanabe and Zhou predictions at the observation depths. The Jame rows come from archived summaries because the thesis profiles are excluded. The last command recalculates the Sobol indices from saved model outputs.

## Repeat a column test

```sh
python run_column.py v640_watanabe_0p46_rigid
python run_column.py v640_watanabe_0p46_p1MPa
```

These runs use the same initial water content (0.46) and a 640-cell mesh. At 48 h the RMSE of unfrozen water content at the two probes in the top 10 cm is 0.136 for the rigid model and 0.004 for the 1 MPa limit. Each run reads its archived configuration and writes a separate `local_` directory under `calc/results/`. Use `python run_column.py --help` to list the available runs.

For the Ming and Li experiment, the base supplies water. Task 3 sets the bottom pressure head to −0.5 m, the pressure limit to 0.15 MPa and the maximum time step to 60 s.

```sh
python hpc/hpc_open.py 3
python verify_results.py --rerun
```

At 72 h the archived heave is 2.4221 mm. A Windows run gave the same heave to four decimal places. One of the 640 total water values exceeded the pointwise tolerance, so the strict test returned a nonzero exit code. See [the 72 h comparison](NUMERICAL_CHECKS.md).

## Files and units

| Location | Contents |
|---|---|
| `calc/solver/` | `multicase_bounded.py` solves both column variants. The `irrev` and `swccdil` files test irreversible pore opening and changes in the water retention curve. |
| `calc/cases/` and `calc/verification/` | Material properties, boundary conditions and reference solutions for conduction with phase change |
| `calc/results/` | Closed columns at observation times and final profiles for the pressure sweep |
| `hpc_results/open/` | Open column at 12 h intervals |
| `analysis/` | Validation errors, grid and pressure comparisons, heave, water intake and storage |
| `hpc/` and `hpc_results/analysis/` | Ensemble drivers, scalar outputs, uncertainty bands and Sobol indices |

In each profile, `depth_m` is depth from the top, `T_C` is temperature in °C, `reaction_Pa` is pressure in Pa and `J` is the local stretch. The arrays `theta` and `theta_l` give total and liquid water per unit initial volume. Divide `theta_l` by `J` for liquid content per unit current volume. The integral of `J - 1` over the original column gives heave in metres.

The archive contains selected profiles and ensemble summaries. It omits intermediate solver states, figure artwork and the Jame profiles. [Data sources](data/SOURCES.md) lists each digitized series and its origin. The rightsholders retain all existing rights to the original material. See [rights and permissions](NOTICE.md).
