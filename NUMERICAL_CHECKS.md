# Numerical checks

## Open column at 72 h

A Windows run of `python hpc/hpc_open.py 3` and the archived cluster run used the same parsed configuration. Their initial total water, liquid water, temperature and stretch arrays agree exactly. Both completed 72 simulated hours with five rejected steps. The cluster log records 4,397 accepted steps and the Windows log records 4,398.

After the common time of 139,380 s, the first differing accepted increments were 30 s in the archived run and 60 s on Windows. The earlier profiles already show small floating-point differences. The logs establish different step sequences. They do not isolate the cause of the numerical difference.

| Quantity at 72 h | Result |
|---|---:|
| Archived heave (mm) | 2.4221032374 |
| Windows heave (mm) | 2.4221032050 |
| Absolute difference (mm) | 0.0000000324 |
| Reported heave in the article (mm) | 2.4 |

The strict pointwise test uses absolute tolerance 1e-6 and relative tolerance 1e-5. The reference is the archived array. **One total water value exceeds this tolerance** at zero-based index 256. The archived value is 0.5144682425 and the Windows value is 0.5144594629. The strict rerun command returns a nonzero status in this case. The original solver settings, tolerances and stored reference values are unchanged.

| Field | Maximum absolute difference | Cells outside tolerance out of 640 |
|---|---:|---:|
| Total water content per initial volume | 8.780e-6 | 1 |
| Unfrozen water content per initial volume | 1.261e-8 | 0 |
| Temperature (degrees Celsius) | 7.571e-8 | 0 |
| Stretch | 9.574e-6 | 0 |

The heave test passes its 0.0001 mm limit. The short Zhou test also ran to completion.

## Zhou column at 24 h

For the 640-cell run with a 1 MPa pressure limit, cells 20 and 21 (counting from the top) straddle the onset of pore expansion. At their mean temperature, the water content increases from 0.431523 to 0.433610 across the search interval. The peak lies near 0.432308.

| Face conductivity | m/s |
|---|---:|
| Four candidates used in the calculation | 3.86483e-23 |
| Largest value on a uniform grid of 100,001 points | 4.08298e-23 |

The four-point rule reproduces the saved face flux. The scan changes that flux by 6.33e-19 m/s at this face and time. This local difference gives no bound on the accumulated profile error. The [face check](analysis/check_face.py) reads the original state and leaves the time integration unchanged.

## Ice content near melting

In the wet Watanabe column, the initial porosity is 0.56 and the saturated water content of the retention curve is 0.617. At −0.05 °C, a trial state with a total water content of 0.561 and a pressure limit of 1 MPa can give a finite energy but a negative ice content. The bounded solvers now reject such Newton iterates. The tolerance of 1e-12 in ice volume fraction allows for roundoff.

Run `python analysis/check_phase.py` to exercise the line search acceptance test and inspect the archived profiles. The check covers saved states only. The original simulations predate this guard.
