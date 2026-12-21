.. _getting_started:

===============
Getting Started
===============

This guide gives the main concepts of diive and the workflows that most users start with:
quality control, gap-filling, plots and time series analysis.

``import diive as dv`` gives access to ten domain namespaces: ``dv.outliers``,
``dv.gapfilling``, ``dv.flux``, ``dv.analysis``, ``dv.plotting``, ``dv.times``,
``dv.variables``, ``dv.corrections``, ``dv.qaqc`` and ``dv.events``. Some utilities, for
example the loaders of the example data, are directly on ``dv``. All code samples below use
the example data that comes with diive.

Core Concepts
=============

**Feature engineering**
   ``FeatureEngineer`` makes 8 types of features from your data: lag features, rolling
   statistics, differences, EMA (exponential moving average), polynomial terms, STL
   decomposition, timestamp components and a record number. The machine learning
   gap-filling models use these features.

**Gap-filling**
   Gap-filling calculates values for the missing records of a time series. diive has
   random forest, XGBoost, MDS (marginal distribution sampling, from records with similar
   meteorological conditions) and linear interpolation. In the flux post-processing chain,
   XGBoost is the main gap-filling method.

**Quality control and outlier detection**
   The outlier tests flag bad values before the analysis. diive has tests with absolute
   limits, Hampel filters, z-scores, local standard deviation, Local Outlier Factor and
   others. Each test gives a flag and a filtered series, so you can see which records it
   removes.

**Flux post-processing chain**
   For eddy covariance data, diive has the post-processing chain of Swiss FluxNet:
   Level 2 (quality flags), Level 3.1 (storage term), Level 3.2 (outlier removal),
   Level 3.3 (u* filter), Level 4.1 (gap-filling) and Level 4.2 (partitioning of NEE into
   GPP and RECO). :doc:`flux_postprocessing` explains the methods. :doc:`command_line`
   shows how to run the full chain from a site file, without Python code.

Your First Analysis
===================

A short run from start to end: load the data, remove outliers, make the features, fill the
gaps and plot the result.

.. code-block:: python

   import matplotlib.pyplot as plt

   import diive as dv

   # 1. Load the bundled example data (CH-DAV, 2013-2022, 30-minute records)
   df = dv.load_exampledata_parquet()
   df = df.loc['2020'].copy()
   print(f"{len(df)} records, {len(df.columns)} variables")

   # 2. Flag implausible values in the CO2 flux and remove them
   detector = dv.outliers.AbsoluteLimits(series=df['NEE_CUT_REF_orig'], minval=-20, maxval=10)
   detector.calc()
   print(f"{(detector.flag == 2).sum()} records flagged as outliers")

   # 3. Build features for the gap-filling model
   model_df = df[['Tair_f', 'VPD_f', 'Rg_f']].copy()
   model_df['NEE'] = detector.filteredseries
   engineer = dv.gapfilling.FeatureEngineer(
       target_col='NEE',
       features_lag=[-1, -1],
       features_rolling=[12],
       vectorize_timestamps=True,
   )
   df_engineered = engineer.fit_transform(model_df)

   # 4. Train a Random Forest and fill the gaps
   model = dv.gapfilling.RandomForestTS(
       input_df=df_engineered,
       target_col='NEE',
       verbose=0,
       n_estimators=20,
       random_state=42,
       n_jobs=-1,
       shap_max_rows=500,
   )
   model.trainmodel(showplot_scores=False, showplot_importance=False)
   model.fillgaps(showplot_scores=False, showplot_importance=False)
   gapfilled = model.results.gapfilled
   print(f"R2 on the held-out test set: {model.scores_traintest_['r2']:.3f}")

   # 5. Plot the result
   fig, ax = plt.subplots(figsize=(12, 4))
   dv.plotting.TimeSeries(series=gapfilled).plot(ax=ax)
   plt.show()

``n_estimators=20`` makes the sample fast. For real data, use some hundred trees.

Working with Data
=================

**Loading Data**

The example datasets come with the package. Their loaders have no arguments:

.. code-block:: python

   import diive as dv

   # CH-DAV eddy covariance fluxes and meteo, 2013-2022, 30-minute records
   df = dv.load_exampledata_parquet()
   print(df.shape)
   print(df.index.name, df.index.min(), df.index.max())

   # CH-LAE flux post-processing chain data, 2016-2017
   df_lae = dv.load_exampledata_parquet_lae()

``diive.configs.exampledata`` has more loaders, for example files in the EddyPro, FLUXNET,
TOA5, ICOS and generic CSV formats.

For your own data, ``dv.load_parquet`` reads a parquet file and ``dv.ReadFileType`` reads
the supported text formats. You can also read the data with pandas. The result must have a
datetime index.

**Data Structure**

diive uses a pandas DataFrame with a datetime index. The name of the index tells the
position of the timestamp in the averaging period: ``TIMESTAMP_MIDDLE``, ``TIMESTAMP_START``
or ``TIMESTAMP_END``. All timestamps of a dataset must use the same UTC offset.
``TimestampSanitizer`` checks the name, finds the time resolution, removes duplicates and
fills date gaps with NaN rows:

.. code-block:: python

   import numpy as np
   import pandas as pd

   import diive as dv

   index = pd.date_range('2020-01-01 00:15:00', periods=48 * 30, freq='30min',
                         name='TIMESTAMP_MIDDLE')
   df = pd.DataFrame({'TA': np.random.normal(5, 3, len(index))}, index=index)

   sanitizer = dv.times.TimestampSanitizer(data=df, nominal_freq='30min', verbose=False)
   df = sanitizer.get()
   print(sanitizer.get_status())

Common Workflows
================

**Workflow 1: Quality Control**

An outlier test takes a Series, not a DataFrame. Call ``.calc()``, then read the results
from ``.flag`` (0 = good, 2 = outlier, NaN = no test possible) and ``.filteredseries`` (the
input with the flagged records set to NaN). To use more tests one after the other, give the
filtered series of one test to the next test:

.. code-block:: python

   import diive as dv

   df = dv.load_exampledata_parquet()
   series = df.loc['2020', 'NEE_CUT_REF_orig']

   # Step 1: absolute limits
   abslim = dv.outliers.AbsoluteLimits(series=series, minval=-20, maxval=10)
   abslim.calc()

   # Step 2: Hampel filter for spikes, applied to what the first test left behind
   hampel = dv.outliers.Hampel(
       series=abslim.filteredseries,
       lat=46.815,
       lon=9.855,
       utc_offset=1,
       n_sigma=5.5,
       window_length=48 * 13,
   )
   hampel.calc(repeat=True)

   cleaned = hampel.filteredseries
   n_removed = series.notna().sum() - cleaned.notna().sum()
   print(f"{n_removed} of {series.notna().sum()} measured records removed")

By default, ``Hampel`` tests daytime and nighttime records separately. It compares a
daytime record with the daytime records of the window, and a nighttime record with the
nighttime records. For this, it needs ``lat``, ``lon`` and ``utc_offset``. To test all
records together with one threshold, use ``separate_day_night=False``.

For a longer sequence of tests with a combined quality flag, use
``StepwiseOutlierDetection`` from ``diive.preprocessing.outlier_detection`` together with
``dv.qaqc.FlagQCF``.

**Workflow 2: Gap-Filling**

Make the features one time and use them for all models:

.. code-block:: python

   import diive as dv

   TARGET = 'NEE_CUT_REF_orig'

   df = dv.load_exampledata_parquet()
   df = df.loc['2020', [TARGET, 'Tair_f', 'VPD_f', 'Rg_f']].copy()

   engineer = dv.gapfilling.FeatureEngineer(
       target_col=TARGET,
       features_lag=[-2, -1],
       features_rolling=[12, 24],
       features_diff=[1],
       features_ema=[6, 24],
       vectorize_timestamps=True,
   )
   df_engineered = engineer.fit_transform(df)

   rf = dv.gapfilling.RandomForestTS(
       input_df=df_engineered, target_col=TARGET, verbose=0,
       n_estimators=20, random_state=42, n_jobs=-1, shap_max_rows=500)
   rf.run(showplot_scores=False, showplot_importance=False)

   xgb = dv.gapfilling.XGBoostTS(
       input_df=df_engineered, target_col=TARGET, verbose=0,
       n_estimators=20, random_state=42, n_jobs=-1, shap_max_rows=500)
   xgb.run(showplot_scores=False, showplot_importance=False)

   print(f"Random Forest R2 (held-out): {rf.results.scores_traintest['r2']:.3f}")
   print(f"XGBoost R2 (held-out):       {xgb.results.scores_traintest['r2']:.3f}")

   gapfilled = rf.results.gapfilled
   flag = rf.results.flag  # 0 = observed, 1 = gap-filled, 2 = fallback
   print(f"{(flag > 0).sum()} of {len(flag)} records filled")

``.run()`` does ``.trainmodel()`` and then ``.fillgaps()``. ``.results`` holds the
results: the gap-filled series, the flag, the in-sample scores (``.scores``), the held-out
scores (``.scores_traintest``), the SHAP feature importances and the trained model.

By default (``test_split='gaps'``), ``.scores_traintest`` comes from artificial gaps with
the lengths of the real gaps of the target. The model property ``scores_traintest_by_class_``
gives the scores per gap length. With ``test_split='random'``, the test records are a random
part of the complete rows. Their measured neighbours are then in the training data. Thus the
score is better than the score for real gaps of hours or days.

**Workflow 3: Visualization**

A plot class works in two steps. The constructor takes the data and the calculation
parameters. ``plot()`` takes the axes and the style. Use ``FormatStyle`` for the title,
labels, units, font sizes and grid:

.. code-block:: python

   import matplotlib.pyplot as plt

   import diive as dv

   df = dv.load_exampledata_parquet()
   df = df.loc['2020'].copy()

   # Time series
   fig, ax = plt.subplots(figsize=(12, 4))
   dv.plotting.TimeSeries(series=df['Tair_f']).plot(
       ax=ax, format_style=dv.plotting.FormatStyle(title='Air temperature', yunits='(degC)'))
   plt.show()

   # Heatmap: one row per date, one column per time of day
   fig, ax = plt.subplots(figsize=(6, 9))
   dv.plotting.HeatmapDateTime(series=df['Tair_f']).plot(ax=ax)
   plt.show()

   # Diel cycle: median with interquartile band, one curve per month
   fig, ax = plt.subplots(figsize=(9, 5))
   dv.plotting.DielCycle(series=df['LE_f']).plot(
       ax=ax, agg='median', band='iqr', each_month=True)
   plt.show()

``plot()`` takes an ``ax``. Thus you can draw the same object more than one time with a
different style. You can also put diive plots into your own matplotlib figures.

**Workflow 4: Time Series Analysis**

Divide a series into the trend, the seasonal component and the residual:

.. code-block:: python

   import diive as dv

   df = dv.load_exampledata_parquet()
   series = df.loc['2020', 'Tair_f']

   # A seasonal period of 48 records is one day at 30-minute resolution
   stl = dv.analysis.SeasonalTrendDecomposition(series=series, method='stl',
                                                seasonal_period=48)

   trend = stl.trend
   seasonal = stl.seasonal
   residual = stl.residual

   print(stl.summary())
   print(f"Seasonality strength: {stl.seasonality_strength:.3f}")

diive calculates the components when you use them first, and keeps them. ``detrend()``
and ``deseasonalize()`` give the series without one component.

Examples
========

The repository has example scripts in
`examples/ <https://github.com/holukas/diive/tree/main/examples>`__, sorted by topic:

- **visualization**: time series, heatmaps, histograms, diel cycles, ridgelines, wind roses
- **gapfilling**: Random Forest, XGBoost, MDS, linear interpolation, long-term filling
- **preprocessing**: outlier detection, corrections, stepwise screening
- **flux**: post-processing chain, u* threshold detection, NEE partitioning, uncertainty, flux footprint
- **analysis**: correlation, decomposition, gap statistics, harmonic analysis
- **times**, **features**, **fits**, **io**, **events**: other tools

`examples/CATALOG.md <https://github.com/holukas/diive/blob/main/examples/CATALOG.md>`_
lists all of them. The :ref:`Example Gallery <examples_gallery>` shows the same scripts
with their output.

API Reference
=============

The :ref:`API Reference <api_reference>` lists all public classes and functions, with one
page per namespace:

- :ref:`dv.outliers <api_outliers>`: detection methods, including ``AbsoluteLimits`` and ``Hampel``
- :ref:`dv.gapfilling <api_gapfilling>`: ``FeatureEngineer``, ``RandomForestTS``, ``XGBoostTS``, ``FluxMDS``
- :ref:`dv.plotting <api_plotting>`: ``TimeSeries``, ``HeatmapDateTime``, ``DielCycle``, ``FormatStyle``
- :ref:`dv.analysis <api_analysis>`: ``SeasonalTrendDecomposition``, ``GapStats``, ``Histogram``
- :ref:`dv.flux <api_flux>`: post-processing chain, u* filtering, partitioning, uncertainty, footprint
- :ref:`dv.times <api_times>`: ``TimestampSanitizer``, ``DetectFrequency``, resampling
- :ref:`dv.variables <api_variables>`, :ref:`dv.corrections <api_corrections>`,
  :ref:`dv.qaqc <api_qaqc>`, :ref:`dv.events <api_events>`

Helpful Resources
=================

- :ref:`FAQ <faq>`: common questions and troubleshooting
- :ref:`Contributing <contributing>`: how to contribute and set up a development environment
- `GitHub Issues <https://github.com/holukas/diive/issues>`_: bug reports and feature requests
- `diive on GitHub <https://github.com/holukas/diive>`_: source code

Tips
====

1. **Check the timestamp first.** Almost all workflows of diive need a regular datetime
   index with a correct name.

2. **Make the features one time.** Many gap-filling models can use the same DataFrame of
   features. The comparison of the models is then fast, and all models get the same input.

3. **Start with simple tests.** Absolute limits find the large errors. Then add the
   statistical tests, and look at what each test removes.

4. **Read the docstrings.** The docstring of each class gives the parameters, the units
   and the day/night arguments. diive does not check the units.

5. **Copy from the examples.** The scripts in ``examples/`` work with the current version.

Next Steps
==========

- Use the quality control workflow above on one of your own variables.
- Find a script for your task in `examples/ <https://github.com/holukas/diive/tree/main/examples>`__.
- To process eddy covariance fluxes from a site file, read :doc:`command_line`.
- Read the :ref:`API Reference <api_reference>` for all classes and functions.
- If something does not work as you expect, read the :ref:`FAQ <faq>`.
