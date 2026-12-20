# Heat and water flow in freezing soils

Muchun Liu, Meng Fan and Zhen Liu. [Coupled heat and water flow in freezing soils: Ice pressure, pore expansion, and phase composition](https://doi.org/10.1016/j.compgeo.2026.108961). *Computers and Geotechnics*, 108961.

The finite volume solver tracks temperature, liquid water and ice in a freezing soil column. The two models differ in what happens when ice fills the pores. The rigid model (the non-deformable skeleton in the article) holds the pore volume fixed. The second model allows the pores to expand once ice pressure reaches a prescribed limit.

## Check the archived results

Run these commands from the repository root with Python 3.11 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python smoke.py
python verify_results.py
python analysis/check_profiles.py
python analysis/check_mesh.py
python analysis/check_phase.py
python hpc/sobol_analysis.py --archive
```

Each run of `smoke.py` starts a 32-cell Zhou column from its initial state and advances it for 0.25 h. The solver writes the run to a new folder under `calc/results/`.

The other commands use saved results.

- `verify_results.py` checks the water balance at half-hour intervals, calculates heave from cell stretch, and checks the peak ice pressure. It also recalculates errors at the two shallow Watanabe probes and rebuilds [Table 3](tables/table3.md).
- `analysis/check_profiles.py` recalculates 25 rows of errors. It averages the Mizoguchi predictions over slices and interpolates the Watanabe and Zhou predictions at observation depths. The Jame rows in Table 3 use archived summaries because the thesis profiles are excluded.
- `analysis/check_mesh.py` compares total water, unfrozen water and ice with the Zhou measurements at 24 h on four meshes. The eight [model profiles](analysis/zhou24/) contain the cell depths, air content, stretch, total water and liquid water.
- `hpc/sobol_analysis.py --archive` recalculates the Sobol indices from saved model outputs.

### Ice content in the wetter Zhou column

The effect of the 1 MPa limit on ice content depends on the mesh. The table gives the root mean square error in water equivalent at 24 h. See the [full results](analysis/rmse_vs_mesh_zhou24.csv) for the errors in total and unfrozen water.

| Cells | Rigid | 1 MPa |
|---:|---:|---:|
| 160 | 0.037065 | 0.069408 |
| 320 | 0.023448 | 0.079794 |
| 640 | 0.149592 | 0.034485 |
| 1280 | 0.129832 | 0.032372 |

The 1 MPa error at 640 cells is close to a rounding boundary. The archived value is 0.034485. A repeat calculation on the cluster gave 0.034738. The table reports the archived profiles.

### Hydraulic conductivity at a cell face

At the mean face temperature, the solver compares the two cell water contents and two thresholds clipped to the interval between them. These thresholds mark the end of the all-liquid branch and the onset of saturation. The four values need not include the maximum conductivity when the pores begin to expand.

Run `python analysis/check_face.py` to compare the archived flux with the four-point rule and locate the additional peak in the [Zhou profile at 24 h](NUMERICAL_CHECKS.md#zhou-column-at-24-h).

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

## Ensemble runs

Sobol indices are undefined for a constant output, such as heave in the rigid column. The analysis omits those outputs and uses complete sets of paired samples for the others.

The Newton residual tolerance is 2e-10 by default. The [run list](calc/case_overrides.csv) gives the exceptions in Appendix C. Of the 103 Sobol runs and one Latin hypercube run in this list, 101 used 2e-9 and three used 1e-8. Both drivers select the recorded tolerance by run name. All use a minimum step of 1e-5 s. No tolerance changes during a run.

With `SOBOL_N` unset, `hpc/hpc_sobol.py` covers tasks 0–4607 for both models. The rigid extension in `hpc/hpc_sobol_ext512.py` covers tasks 0–6911. The Latin hypercube driver `hpc/hpc_uq640.py` covers tasks 0–799. Each driver takes one task number. Use a fresh results directory to repeat completed runs. The drivers skip names already marked complete.

## Files and units

| Location | Contents |
|---|---|
| `calc/solver/` | `multicase_bounded.py` solves both column variants. The `irrev` and `swccdil` files test irreversible pore opening and changes in the water retention curve. |
| `calc/cases/` and `calc/verification/` | Material properties, boundary conditions and reference solutions for conduction with phase change |
| `calc/results/` | Closed columns at observation times and final profiles for the pressure sweep |
| `hpc_results/open/` | Open column at 12 h intervals |
| `analysis/` | Validation errors, grid and pressure comparisons, heave, water intake and storage |
| `hpc/` and `hpc_results/analysis/` | Ensemble drivers, scalar outputs, uncertainty bands and Sobol indices |

In the full column profiles, `depth_m` is depth from the top, `T_C` is temperature in °C, `reaction_Pa` is pressure in Pa and `J` is the local stretch. The arrays `theta` and `theta_l` give total and liquid water per unit initial volume. Divide `theta_l` by `J` for liquid content per unit current volume. The integral of `J - 1` over the original column gives heave in metres.

The archive contains selected profiles and ensemble summaries. It omits intermediate solver states, figure artwork and the Jame profiles. [Data sources](data/SOURCES.md) lists each digitized series and its origin. The rightsholders retain all existing rights to the original material. See [rights and permissions](NOTICE.md).
