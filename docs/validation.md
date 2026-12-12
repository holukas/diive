# Validation against reference codes

Some methods in diive are ports of a reference code, for example of ONEFlux or REddyProc. A port
must give the same results as its reference code when both get the same input. This page shows
how closely each port agrees with its reference code, and how long each one takes for the same
calculation.

## How we check

For each port we use a test program that runs outside the diive package. It gives the same input
values to diive and to the reference code, and then compares the two results record by record.
Because the input is the same, a difference in the results comes from the calculation.

"Identical" in the tables means that every value is the same to the last bit. Where values are
not identical, the tables give the largest difference.

## What the times show

The times show how long one calculation takes on one computer. They are not a rating of the
reference codes. ONEFlux is the processing pipeline of FLUXNET and ICOS. It processes a site
from the half-hourly fluxes to the final data product, and it does much more than the single
steps that we time here. Its code is open source. The open code lets us check diive against
ONEFlux record by record. We thank the ONEFlux team for this.

REddyProc is an R package for the gap-filling and partitioning of eddy covariance data. Many
research groups use it, also through its online tool. Its code is open source too, and we thank
the REddyProc team in the same way.

We measure the times as follows:

- All times come from one computer: Intel Core i7-13700F (16 cores, 24 threads), 32 GB RAM,
  Windows 11, power plan "High performance". No other work runs during a measurement.
- The timer starts before the calculation and stops after it. Reading the input data and writing
  the results are outside the timer.
- Some reference functions write intermediate files during the calculation. This is part of their
  normal operation, so the time includes it.
- Each side makes 6 calls in one process. The first call can be slower, for example because
  Python loads modules or compiles code at that time. The tables show the median of the other
  5 calls.
- Both sides use one thread. With the default number of threads, the times change by 5 % or
  less.

The last column divides the time of the reference code by the time of diive. A value above 1
means that diive is faster. A value below 1 means that the reference code is faster. The tables
show both cases.

## Flux partitioning (Level 4.2)

### ONEFlux

The diive ports are `NighttimePartitioningOneFlux` (Reichstein et al. 2005) and
`DaytimePartitioningOneFlux` (Lasslop et al. 2010). In the flux post-processing chain they run
with `PartitioningNEE(mode='oneflux')` and write the columns `*_NT_OF` and `*_DT_OF`.

The reference is ONEFlux 1.3.7-rc: `flux_partition` for the nighttime method and
`flux_part_gl2010` for the daytime method. Both are written in Python. ONEFlux 1.3.7-rc was
written for NumPy 1, so we run it with NumPy 1.26.4. diive runs with NumPy 2.4.6.

Test data: CH-Dav 2016 is the example data set of diive. CH-Lae 2018 and US-Ha1 2024 come from
the FLUXNET v1.3 releases of these sites. NEE counts as measured where its quality flag is 0.

Versions: diive 0.93.0, ONEFlux 1.3.7-rc, Python 3.12. Measured on 12 December 2026.

```{csv-table} diive and ONEFlux partitioning: agreement and time for one year of data
:file: validation/partitioning_oneflux.csv
:header-rows: 1
```

The nighttime results are identical in every record. In the daytime method, every fitted
parameter of every window is identical. GPP and RECO differ by at most 5.0e-6 µmol m-2 s-1.
Both programs keep GPP and RECO as 32-bit floating-point numbers, and they write these numbers
to file in two different text formats. The small difference comes from this conversion, not
from the calculation.

The table shows 3 of 36 checked runs. All runs together use 10 sites, half-hourly and hourly
data, data with extra gaps, and other test cases. In all 36 runs the nighttime results are identical. In
all runs that ONEFlux completes, every daytime fit is identical. In 3 runs, a gap-filled driver
has gaps. In this case ONEFlux does not partition the daytime data of that year. diive
partitions the records that have all drivers.

### REddyProc

The diive ports are `NighttimePartitioningReddyProc` (Reichstein et al. 2005) and
`DaytimePartitioningReddyProc` (Lasslop et al. 2010). In the flux post-processing chain they run
with `PartitioningNEE(mode='reddyproc')` and write the columns `*_NT_RP` and `*_DT_RP`.

The reference is REddyProc 1.3.4 (Wutzler et al. 2018) in R 4.5.3: `sMRFluxPartition` for the
nighttime method and `sGLFluxPartition` for the daytime method. The daytime method runs without
the bootstrap of the parameter uncertainty (`nBootUncertainty = 0`). In the daytime method, both
sides use the same NEE uncertainty: the values from the MDS gap-filling of REddyProc.

The test data are the same as for ONEFlux (CH-Dav 2016 and CH-Lae 2018). The R time includes
only the partitioning call. Data preparation in R is outside the timer.

Versions: diive 0.93.0, REddyProc 1.3.4, R 4.5.3, Python 3.12. Measured on 12 December 2026.

```{csv-table} diive and REddyProc partitioning: agreement and time for one year of data
:file: validation/partitioning_reddyproc.csv
:header-rows: 1
```

GPP and RECO are in µmol m-2 s-1. The diive ports copy the numerical routines that REddyProc
uses in R, for example the fit with `nls` and the optimizer `optim`. Thus diive does the same
calculation steps in the same sequence. The small differences that remain come from the
arithmetic of R on Windows. R calculates some exponential functions and sums with 80-bit
precision, and Python uses 64-bit precision. In the nighttime method, this changes only the last
bit of some values.

The table shows 2 of 33 checked runs. All runs together use 8 sites, data with extra gaps, and
other test cases. In all runs, the nighttime GPP and RECO differ by less than 1e-14. In 3 runs
(DE-Hai 2024, GF-Guy 2023 and GF-Guy 2024), REddyProc and diive both stop the nighttime method,
because fewer than 3 periods give a valid E0. In 30 runs, the daytime GPP and RECO differ by at most 0.022 in a single half-hour, and the annual sums
differ by at most 0.005 %.

In 3 runs (AU-GWW 2023, FI-Hyy 2023 and FI-Hyy 2024), the daytime differences are larger. Some
windows of these years have only 10 to 17 records, and the fit in such a window is very
sensitive. The last-bit difference can then change the fitted parameters of such a window, or
decide whether the window is accepted or rejected. Single half-hours then differ by up to 3.2, and the annual RECO by up to 2.1 %.

## More methods

Tables for the other ports will follow: MDS gap-filling (ONEFlux and REddyProc), USTAR threshold
detection (ONEFlux and REddyProc), the selection of the reference
USTAR scenario (ONEFlux), and the flux footprint (Kljun et al. 2015).

Some methods in diive have no reference code with the same rules, so this page does not list
them. Examples are `FluxMDS(mode='diive')` and `boundary_layer_height`.

## References

Lasslop, G., Reichstein, M., Papale, D., Richardson, A. D., Arneth, A., Barr, A., Stoy, P., &
Wohlfahrt, G. (2010). Separation of net ecosystem exchange into assimilation and respiration
using a light response curve approach: critical issues and global evaluation. Global Change
Biology, 16(1), 187-208. https://doi.org/10.1111/j.1365-2486.2009.02041.x

Pastorello, G., Trotta, C., Canfora, E., et al. (2020). The FLUXNET2015 dataset and the ONEFlux
processing pipeline for eddy covariance data. Scientific Data, 7, 225.
https://doi.org/10.1038/s41597-020-0534-3

Reichstein, M., Falge, E., Baldocchi, D., et al. (2005). On the separation of net ecosystem
exchange into assimilation and ecosystem respiration: review and improved algorithm. Global
Change Biology, 11(9), 1424-1439. https://doi.org/10.1111/j.1365-2486.2005.001002.x

Wutzler, T., Lucas-Moffat, A., Migliavacca, M., Knauer, J., Sickel, K., Šigut, L., Menzer, O., &
Reichstein, M. (2018). Basic and extensible post-processing of eddy covariance flux data with
REddyProc. Biogeosciences, 15(16), 5015-5030. https://doi.org/10.5194/bg-15-5015-2018
