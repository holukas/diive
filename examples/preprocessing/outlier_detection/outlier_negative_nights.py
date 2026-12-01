"""
===========================
Negative Nighttime Fluxes
===========================

Remove nighttime NEE that lies further below zero than its random uncertainty explains.

At night NEE is respiration, so its true value is zero or positive. Noise still pushes some
measured values below zero, and those are fine. Two tests remove only what noise cannot explain:

- ``NegativeNighttime`` tests each nighttime record against its own uncertainty and catches
  single values far below zero.
- ``NegativeNights`` tests the median of each night and removes all records of a night that is
  shifted below zero as a whole, for example by an open-path analyser in fog.
"""

# %%
# Load one year of NEE
# ^^^^^^^^^^^^^^^^^^^^
#
# Measured NEE of the CH-DAV example data for 2018, after u* filtering.

import numpy as np

import diive as dv

LAT, LON, UTC_OFFSET = 46.81533, 9.85591, 1  # CH-DAV

df = dv.load_exampledata_parquet()
df = df.loc[df.index.year == 2018, ['NEE_CUT_REF_orig', 'NEE_CUT_REF_f', 'Tair_f', 'VPD_f', 'Rg_f']].copy()
df['VPD_f'] = df['VPD_f'].multiply(0.1)  # hPa -> kPa, as RandomUncertaintyPAS20 expects
print(f"Measured NEE records in 2018: {df['NEE_CUT_REF_orig'].count():,}")

# %%
# Random uncertainty of each record
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Both tests need the random uncertainty of each record in the units of the flux. Here it is the
# PAS20 random uncertainty (Pastorello et al. 2020), the spread of measured fluxes under similar
# conditions. EddyPro's ``FC_RANDUNC_HF`` or the larger of both also work.
#
# PAS20 grows with bad values, because they widen the spread they are part of. Calculate it after
# the other outlier tests. Here it comes from the data before the errors of the next step.

randunc = dv.flux.RandomUncertaintyPAS20(
    df=df,
    fluxcol='NEE_CUT_REF_orig',
    fluxgapfilledcol='NEE_CUT_REF_f',
    tacol='Tair_f',
    vpdcol='VPD_f',
    swincol='Rg_f',
)
randunc.run()
uncertainty = randunc.randunc_series
print(f"Median uncertainty: {uncertainty.median():.2f} umol m-2 s-1")

# %%
# Add errors
# ^^^^^^^^^^
#
# Three autumn nights are shifted down by 6 umol m-2 s-1 and ten single nighttime records get a
# value of -30 umol m-2 s-1. This mimics a wet analyser window and single spikes, so both tests
# have something to find.

nee = df['NEE_CUT_REF_orig'].copy()
hour = nee.index.hour + nee.index.minute / 60

# Three nights shifted below zero, from 18:00 on the date to 08:00 the next morning
shifted_nights = ['2018-10-30', '2018-10-31', '2018-11-09']
for evening in shifted_nights:
    start = np.datetime64(evening) + np.timedelta64(18, 'h')
    night = (nee.index >= start) & (nee.index < start + np.timedelta64(14, 'h'))
    nee.loc[night] = nee.loc[night] - 6

# Ten single records far below zero, at random nighttime timestamps with a value
rng = np.random.default_rng(42)
night_candidates = nee.index[((hour >= 23) | (hour < 3)) & nee.notna().to_numpy()]
spikes = rng.choice(night_candidates, size=10, replace=False)
nee.loc[spikes] = -30

# %%
# Single records: NegativeNighttime
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# A nighttime record is removed when it lies below ``-z`` times its uncertainty. Noise alone
# reaches that far with a probability of at most 2.3 % for ``z=2``. The test also estimates how
# many of the removed records noise alone would have produced. Daytime records are never tested.

negnight = dv.outliers.NegativeNighttime(
    series=nee,
    uncertainty=uncertainty,
    lat=LAT,
    lon=LON,
    utc_offset=UTC_OFFSET,
    z=3,
    showplot=True,
    verbose=True,
)
negnight.calc()

flag = negnight.overall_flag
print(f"Removed records: {int((flag == 2).sum())}")
print(f"Of the 10 spikes: {int((flag.loc[spikes] == 2).sum())} removed")
print(f"Expected from noise alone: {negnight.expected_noise['records']:.1f} records")

# %%
# Whole nights: NegativeNights
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Most records of a shifted night lie within a few uncertainties of zero, so the per-record test
# lets them through. The median of a night has a much smaller standard error, so a shifted night
# stands out. A night runs from noon to noon and is labelled with the date of its evening. Here
# the test runs on the series left after the first test.

negnights = dv.outliers.NegativeNights(
    series=negnight.filteredseries.rename(nee.name),
    uncertainty=uncertainty,
    lat=LAT,
    lon=LON,
    utc_offset=UTC_OFFSET,
    z=2,
    min_records=6,
    showplot=True,
    verbose=True,
)
negnights.calc()

nights = negnights.nights
print(nights.loc[nights['removed'], ['records', 'median', 'se', 'limit']].round(2))
print(f"Shifted nights removed: {nights.loc[shifted_nights, 'removed'].sum()} of {len(shifted_nights)}")

# %%
# In the flux post-processing chain
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# At Level 3.2 both tests are steps of ``StepwiseOutlierDetection``, run after the other outlier
# tests. ``nighttime_uncertainty`` gives four uncertainties per record (EddyPro, PAS20, the larger
# of the two and the pooled spread of nighttime values) and compares what each would remove::
#
#     from diive.flux.postprocessingchain import make_level32_detector, nighttime_uncertainty
#
#     data, sod = make_level32_detector(data)
#     sod.flag_outliers_hampel_test(); sod.addflag()
#     sigma = nighttime_uncertainty(data, sod, randunc_col='FC_RANDUNC_HF',
#                                   ta='TA_F', vpd='VPD_F', swin='SW_IN_F')
#     sod.flag_outliers_negative_night_test(uncertainty=sigma['MAX'], z=3)
#     sod.addflag()
#     sod.flag_outliers_negative_nights_test(uncertainty=sigma['POOLED'], z=2)
#     sod.addflag()
