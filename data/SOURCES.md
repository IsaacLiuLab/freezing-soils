# Sources of the column data

We read the points and lines from the figures below, converted the axis coordinates to physical units and separated experimental series from published calculations. The CSV files contain estimates from the graphs. The number of decimal places reflects the coordinate conversion. No source figures or laboratory files are included.

## Open column

F. Ming and D.-q. Li (2015), [*Mathematical Problems in Engineering*](https://doi.org/10.1155/2015/198986), 198986. [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

The file `ming2015/ming2015_digitized.csv` contains experimental points. Figure 4 gives temperature at two heights above the base. Figures 5, 7 and 8 give surface heave, the gravimetric water content profile at 72 h and cumulative water intake, respectively. Units appear in the variable names. Estimated digitization errors are about 0.05 °C for temperature, 0.1 mm for heave and 0.3 percentage points for water content.

## Mizoguchi

M. Dall'Amico, S. Endrizzi, S. Gruber and R. Rigon (2011), [*The Cryosphere*](https://doi.org/10.5194/tc-5-469-2011), 5, 469–484, Fig. 7. [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

The original experiment was M. Mizoguchi's 1990 soil column test. In `obs/mizoguchi_observed.csv`, each value represents a 1 cm slice at the indicated centre depth in metres. Profiles are available for 12, 24 and 50 h. The file `obs/kanagawa_published_simulation.csv` contains the model curve from the same figure, with depth in millimetres.

## Watanabe and Zhou

J. C. Stuurop, S. E. A. T. M. van der Zee, C. I. Voss and H. K. French (2021), [*Advances in Water Resources*](https://doi.org/10.1016/j.advwatres.2021.103846), 149, 103846. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Figure | File under `obs/` | Experiment |
|---|---|---|
| 3 | `watanabe_48h_digitized.csv` | [Watanabe et al.](https://doi.org/10.2136/vzj2011.0188), three initial water contents at 48 h |
| 4 | `zhou_0p16_digitized.csv` and `zhou_dry_added.csv` | [Zhou et al.](https://doi.org/10.1002/2014WR015640), initial water content 0.16, total water in the first file and the remaining variables in the second |
| 5 | `zhou_0p325_digitized.csv` | Zhou et al., initial water content 0.325 |

Depth `x_m` increases downward from the top. Time is in hours, temperature in °C and volumetric contents in m³/m³. Zhou's ice content is the water equivalent. The `published` group traces the CF-P calculation of Stuurop et al. The `experiment` group follows the symbols in their plots. Watanabe's unfrozen water series combines TDR readings and estimates from temperature. The probe comparison in `analysis/tdr_probe_rmse.csv` uses only the points near probe depths. Estimated digitization errors for Watanabe are about 0.002 in water content and 1 mm in depth. For Zhou's wetter column the estimates are 0.003 in water content and 0.06 °C.

The [full titles and DOI records](references.csv) identify the three direct sources. The licenses above identify the articles from which we read the figures. They do not establish a license for the underlying laboratory datasets or earlier publications.

## Jame test 9

Only aggregate errors appear in `analysis/validation_rmse.csv` and Table 3. The terms for redistributing the digitized profiles are unclear. To reconstruct the inputs, see Figs. 47 and 48 in [Y. W. Jame's doctoral thesis](https://harvest.usask.ca/items/3269b0cb-b89b-4a2f-995c-7b8d3ee3c25e). Read the temperature and moisture profiles at 6 h. Divide gravimetric percentages by 100 and use a dry density of 1,330 kg/m³. Average each piecewise linear profile over the grid cells without rescaling the total mass. The comparisons use 12, 24 and 72 h.
