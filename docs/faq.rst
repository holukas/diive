.. _faq:

==========================
Frequently Asked Questions
==========================

Installation and setup
======================

**Q: What Python versions does diive support?**

A: Python 3.12 and 3.13. Check your version:

   .. code-block:: bash

      python --version

**Q: I get "ModuleNotFoundError: No module named 'diive'"**

A: diive is not installed in the active environment. If you installed it into a
   conda environment, activate it first:

   .. code-block:: bash

      conda activate diive

   Otherwise, install the package:

   .. code-block:: bash

      python -m pip install diive

   :doc:`installation` describes all ways to install diive, including the
   development setup.

**Q: Which version of diive am I using?**

A: Print the version:

   .. code-block:: python

      import diive as dv

      print(dv.__version__)

**Q: Can I install diive on Windows, macOS and Linux?**

A: Yes. The installation steps are the same on all three.

**Q: Is there a graphical user interface?**

A: Yes, a PySide6 desktop app. Install it with the optional ``gui`` extra and
   start it with ``diive-gui``:

   .. code-block:: bash

      python -m pip install "diive[gui]"
      diive-gui

   On Windows, each release also includes the app as a download that runs
   without Python. See :doc:`installation`.

   The GUI only calls into the library, so anything you can do there can also
   be scripted.

Data and loading
================

**Q: How do I load my own data?**

A: Any pandas DataFrame with a datetime index works. Read it however you like:

   .. code-block:: python

      import pandas as pd

      df = pd.read_csv('mydata.csv', index_col=0, parse_dates=True)

   ``pd.read_excel`` works too, but it needs the ``openpyxl`` package, which
   diive does not install.

   diive reads parquet directly and has parsers for common flux and logger file
   formats:

   .. code-block:: python

      import diive as dv
      from diive.configs.filetypes import get_filetypes

      df = dv.load_parquet(filepath='mydata.parquet')

      print(sorted(get_filetypes().keys()))  # supported filetype IDs

      data_df, metadata_df = dv.ReadFileType(
          filetype='EDDYPRO-FLUXNET-CSV-30MIN',
          filepath='eddypro_fluxnet_output.csv',
      ).get_filedata()

**Q: What data format does diive expect?**

A: A pandas DataFrame with:

   - a ``DatetimeIndex`` named ``TIMESTAMP_START``, ``TIMESTAMP_MIDDLE`` or
     ``TIMESTAMP_END``,
   - a regular time resolution of one day or finer (for example 30 min, hourly or
     daily; monthly, weekly and yearly records are not supported yet),
   - the same UTC offset for every timestamp (see below),
   - string column names and numeric values.

   ``TimestampSanitizer`` gets your index into that shape. It sorts, removes
   duplicates and NaT, fills date gaps so the index is continuous, and by
   default converts the timestamp to the middle of the averaging period:

   .. code-block:: python

      import pandas as pd
      import diive as dv

      idx = pd.date_range('2024-06-01 00:30', periods=96, freq='30min',
                          name='TIMESTAMP_END')
      df = pd.DataFrame({'TA': range(96)}, index=idx)

      df = dv.times.TimestampSanitizer(data=df, nominal_freq='30min').get()
      print(df.index.name)  # TIMESTAMP_MIDDLE

**Q: Which UTC offset do the timestamps need?**

A: Any offset, as long as every timestamp of the dataset uses it. diive uses the
   timestamps as they are and takes the offset from you: ``utc_offset`` in the
   functions that need it (for example the day/night split and potential
   radiation), or **Settings > Project settings** in the desktop app. Set it to
   the offset of your data, for example 1 for UTC+01:00 or 2 for UTC+02:00.

   Timestamps whose offset changes within the dataset, for example from a logger
   clock that switches between winter and summer time, do not fit one regular
   time grid. Convert them to one offset first:

   .. code-block:: python

      # Time-zone-aware index, e.g. Europe/Zurich, to UTC+01:00 throughout
      df.index = (df.index.tz_convert('UTC') + pd.Timedelta(hours=1)).tz_localize(None)

**Q: How do I load diive's example data?**

A: The loaders live in ``diive.configs.exampledata``. Two of them are
   re-exported at the top level. None of them take arguments, each one loads one
   specific bundled file:

   .. code-block:: python

      import diive as dv

      df = dv.load_exampledata_parquet()  # CH-DAV, 2013-2022, 30-min

   To see all of them:

   .. code-block:: python

      from diive.configs import exampledata

      print([n for n in dir(exampledata) if n.startswith('load_exampledata')])

   The two used most often are ``load_exampledata_parquet`` (CH-DAV half-hourly
   fluxes and meteo) and ``load_exampledata_parquet_lae_level1_30MIN`` (CH-LAE
   EddyPro output, the input the flux post-processing chain expects).

**Q: My data has gaps (NaN values). Should I fill them before outlier detection?**

A: No. Work with the data as it is, the outlier detection methods handle NaN.
   The usual order is:

   1. detect and remove outliers,
   2. engineer features,
   3. train a gap-filling model,
   4. fill the gaps.

Gap-filling and feature engineering
===================================

**Q: What is the difference between the gap-filling methods?**

A: They differ in whether they train a model and in what they need as input:

   ======================== ======== ======================================= ==============================
   Method                   Training Features                                Use case
   ======================== ======== ======================================= ==============================
   ``RandomForestTS``       yes      engineered features                     robust, interpretable
   ``XGBoostTS``            yes      engineered features                     non-linear, fast
   ``SWINGapFillerXGBoost`` yes      SW_IN_POT, timestamps, opt. drivers     incoming shortwave radiation
   ``FluxMDS``              no       meteorological similarity               fluxes, ONEFlux-compatible
   ``linear_interpolation`` no       none                                    short gaps only
   ======================== ======== ======================================= ==============================

   All of them live in ``dv.gapfilling``. Start with Random Forest. MDS is the
   right choice when you need output comparable to FLUXNET or ONEFlux
   processing: with ``mode='oneflux'`` it reproduces ONEFlux gap-filling bit for
   bit, and ``mode='reddyproc'`` follows REddyProc. The default
   ``mode='diive'`` uses ONEFlux's rules with the symmetric mean of Vekuri et
   al. (2023) in daytime.

**Q: How do I choose feature engineering parameters?**

A: Start with the defaults and adjust from there. Every stage is off unless you
   switch it on:

   .. code-block:: python

      import diive as dv

      df = dv.load_exampledata_parquet()
      df = df.loc['2022-06':'2022-07',
                  ['NEE_CUT_REF_orig', 'Tair_f', 'Rg_f', 'VPD_f']]

      engineer = dv.gapfilling.FeatureEngineer(
          target_col='NEE_CUT_REF_orig',
          features_lag=[-1, 1],                     # one step back and forward
          features_rolling=[12, 24],                # rolling window sizes
          features_rolling_stats=['mean', 'std'],
          features_diff=[1],                        # first-order differences
          features_ema=[6, 24],                     # exponential moving averages
          features_poly_degree=2,                   # squared terms
          features_stl=False,                       # STL is expensive
          vectorize_timestamps=True,                # year, month, hour, ...
      )
      df_engineered = engineer.fit_transform(df)

   ``target_col`` is required, but it only serves to keep the target out of the
   feature set. Engineered columns are named ``.{col}_TYPE{detail}``, for
   example ``.Tair_f_POL2``.

   See :ref:`Getting Started <getting_started>` for a full walk-through.

**Q: Can I use pre-engineered features with more than one model?**

A: Yes, that is what ``FeatureEngineer`` is for. Engineer once, then hand the
   same frame to as many models as you want:

   .. code-block:: python

      import diive as dv

      df = dv.load_exampledata_parquet()
      df = df.loc['2022-06':'2022-07',
                  ['NEE_CUT_REF_orig', 'Tair_f', 'Rg_f', 'VPD_f']]

      engineer = dv.gapfilling.FeatureEngineer(
          target_col='NEE_CUT_REF_orig',
          features_lag=[-1, 1],
          features_rolling=[12, 24],
          features_rolling_stats=['mean', 'std'],
          vectorize_timestamps=True,
      )
      df_engineered = engineer.fit_transform(df)

      rf = dv.gapfilling.RandomForestTS(input_df=df_engineered,
                                        target_col='NEE_CUT_REF_orig',
                                        n_estimators=20, random_state=42, verbose=0)
      rf.run()

      xgb = dv.gapfilling.XGBoostTS(input_df=df_engineered,
                                    target_col='NEE_CUT_REF_orig',
                                    n_estimators=20, random_state=42, verbose=0)
      xgb.run()

      print(f"RF  r2: {rf.results.scores_traintest['r2']:.3f}")
      print(f"XGB r2: {xgb.results.scores_traintest['r2']:.3f}")

      gapfilled = rf.results.gapfilled

**Q: Which score tells me how good the gap-filling is?**

A: ``results.scores_traintest``. That is the held-out score, measured on the
   test split the model never saw. ``results.scores`` is the in-sample score of
   the final model predicting on all complete rows including its own training
   rows, so it is optimistically biased.

   By default (``test_split='gaps'``) the test records are artificial gaps with
   the lengths of the real gaps of the target. The score then describes the
   error for gaps like the real gaps. ``scores_traintest_by_class_`` gives it
   per gap length and for day and night (in the flux chain:
   ``report_traintest_scores_by_gap_length``).

   With ``test_split='random'`` the test records are a random share of the
   complete records, as in diive 0.92 and earlier. The measured neighbours of
   most test records are then in the training data, so the score is better
   than the score for real gaps. At 8 test sites the RMSE of XGBoost was 1 % to
   23 % lower with a random split, median 10 %.

**Q: How do I describe the gap-filling test in a paper?**

A: With the default ``test_split='gaps'``, you can adapt this text:

   .. code-block:: text

      Gap-filling performance was evaluated on artificial gaps that held 25 % of
      the measured records. The gap lengths were drawn from the observed gaps of
      the site (Irvin et al., 2021), and the records in the artificial gaps were
      not used for training. We report RMSE and bias for daytime and nighttime
      separately and by gap length (Moffat et al., 2007).

   Irvin et al. (2021): https://doi.org/10.1016/j.agrformet.2021.108528.
   Moffat et al. (2007): https://doi.org/10.1016/j.agrformet.2007.08.011.

**Q: Why do two runs give different R2 scores on the same data?**

A: Three sources of variation, in order of size:

   - the train/test split, redrawn on every run,
   - the model itself (Random Forest bootstrapping, XGBoost subsampling),
   - SHAP importances, which are estimated on a subsample when
     ``shap_max_rows`` is set.

   Pin ``random_state`` on the model to make a run reproducible:

   .. code-block:: python

      import diive as dv

      model = dv.gapfilling.RandomForestTS(
          input_df=df_engineered,
          target_col='NEE_CUT_REF_orig',
          random_state=42,
      )

   ``np.random.seed()`` does not do this, scikit-learn and XGBoost use their own
   random state.

Outlier detection
=================

**Q: Which outlier detection method should I use?**

A: Depends on what you are looking for:

   - ``AbsoluteLimits``: fixed physical thresholds, for example air temperature
     between -50 and 50 degrees C.
   - ``Hampel``: robust spike detection from a rolling median and MAD.
   - ``LocalSD``: local standard deviation around a running median.
   - ``zScore`` / ``zScoreRolling`` / ``zScoreIncrements``: standard statistics,
     globally, in a rolling window, or on the increments between records.
   - ``LocalOutlierFactor``: density based.
   - ``ManualRemoval`` / ``TrimLow``: known bad periods, and trimming a low tail.

   All of them are in ``dv.outliers``. Start with ``AbsoluteLimits`` to get the
   physically impossible values out, then ``Hampel`` for spikes.

**Q: How do I chain several outlier detection methods?**

A: Use ``StepwiseOutlierDetection``. It is not exported on the ``dv`` namespace,
   import it from its module. Each test runs on what survived the previous one,
   and ``addflag()`` commits a test:

   .. code-block:: python

      import diive as dv
      from diive.preprocessing.outlier_detection import StepwiseOutlierDetection

      df = dv.load_exampledata_parquet().loc['2022-06':'2022-07',
                                             ['NEE_CUT_REF_orig']]

      sod = StepwiseOutlierDetection(
          dfin=df,
          col='NEE_CUT_REF_orig',
          site_lat=46.815,
          site_lon=9.855,
          utc_offset=1,
      )

      sod.flag_outliers_hampel_test(n_sigma=5.5, separate_day_night=True,
                                    showplot=False)
      sod.addflag()

      sod.flag_outliers_zscore_test(thres_zscore=3, showplot=False)
      sod.addflag()

      cleaned = sod.series_hires_cleaned
      flags = sod.flags

   See ``examples/preprocessing/outlier_detection/`` for complete scripts.

**Q: Why is Hampel not flagging my outliers?**

A: ``n_sigma`` is the sensitivity, and the default of 5.5 is deliberately
   conservative. Lower it and more records are flagged:

   .. code-block:: python

      import diive as dv

      series = dv.load_exampledata_parquet().loc['2022-06':'2022-07',
                                                 'NEE_CUT_REF_orig']

      for n_sigma in (5.5, 3, 2):
          hampel = dv.outliers.Hampel(
              series=series,
              lat=46.815, lon=9.855, utc_offset=1,
              n_sigma=n_sigma,
              separate_day_night=True,
          )
          hampel.run(repeat=True)
          n_flagged = int((hampel.overall_flag == 2).sum())
          print(f"n_sigma={n_sigma}: {n_flagged} records flagged")

   Two things to know about the arguments. The detector takes a *Series*, not a
   dataframe plus a column name, and ``lat`` / ``lon`` / ``utc_offset`` are only
   needed when ``separate_day_night=True``. The older ``dfin=`` / ``col=`` /
   ``site_lat=`` spelling now raises an error naming its replacement.

   With ``separate_day_night=True`` you can set ``n_sigma_daytime`` and
   ``n_sigma_nighttime`` separately. Both fall back to ``n_sigma``.

Visualization
=============

**Q: How do I create a time series plot?**

A: ``dv.plotting.TimeSeries`` takes one Series. Plotting classes work in two
   phases: the constructor takes data only, ``plot()`` takes the styling and the
   axes:

   .. code-block:: python

      import matplotlib.pyplot as plt
      import diive as dv

      df = dv.load_exampledata_parquet().loc['2022-06':'2022-07']

      fig, ax = plt.subplots(figsize=(14, 5))
      dv.plotting.TimeSeries(series=df['NEE_CUT_REF_orig']).plot(ax=ax)
      plt.show()

   With ``plot(ax=None)`` the class creates its own figure instead. See
   ``examples/visualization/`` for the other plot types.

**Q: How do I save a plot?**

A: Pass your own axes, then save its figure:

   .. code-block:: python

      import matplotlib.pyplot as plt
      import diive as dv

      df = dv.load_exampledata_parquet().loc['2022-06':'2022-07']

      fig, ax = plt.subplots(figsize=(14, 5))
      dv.plotting.TimeSeries(series=df['NEE_CUT_REF_orig']).plot(ax=ax)
      fig.savefig('myplot.png', dpi=300, bbox_inches='tight')

**Q: Can I customize plot colors and styles?**

A: Titles, labels, units, fonts, colors, grid and legend all go through
   ``FormatStyle``. Data rendering arguments such as ``color``, ``cmap`` and
   ``marker`` stay on ``plot()``:

   .. code-block:: python

      import matplotlib.pyplot as plt
      import diive as dv

      df = dv.load_exampledata_parquet().loc['2022-06':'2022-07']

      style = dv.plotting.FormatStyle(
          title='Net ecosystem exchange',
          ylabel='NEE',
          yunits='(umol m-2 s-1)',
          show_grid=False,
      )

      fig, ax = plt.subplots(figsize=(14, 5))
      ts = dv.plotting.TimeSeries(series=df['NEE_CUT_REF_orig'])
      ts.plot(ax=ax, format_style=style, color='#2196F3')

      # vary a single field
      ts.plot(ax=ax, format_style=style.merged(title='Zoom'))

   A bare ``FormatStyle()`` is the house style, every unset field falls back to
   the standard theme. ``TimeSeries.plot()`` called without ``format_style`` uses
   its own default look instead (white, open frame, light horizontal gridlines,
   left title). You can still reach for matplotlib on the axes afterwards.

Flux processing
===============

**Q: What is the flux post-processing chain?**

A: The Swiss FluxNet post-processing workflow for eddy covariance data, in six
   levels:

   - **L2**: quality flag expansion from the EddyPro output
   - **L3.1**: storage correction (``FC`` plus storage term becomes ``NEE``)
   - **L3.2**: outlier removal
   - **L3.3**: USTAR filtering
   - **L4.1**: gap-filling (MDS, Random Forest, XGBoost)
   - **L4.2**: NEE partitioning into GPP and RECO (optional)

   Each level is a function that takes a ``FluxLevelData`` container and returns
   a new one. Nothing is mutated in place, so you can branch off any level:

   .. code-block:: python

      from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
      from diive.flux.postprocessingchain import (
          init_flux_data, run_level2, run_level31,
          make_level32_detector, run_level32,
          run_level33_constant_ustar, run_level41_mds,
      )

      df = load_exampledata_parquet_lae_level1_30MIN().loc['2024-07':'2024-07']
      # init_flux_data calculates these itself and refuses to overwrite them
      df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME')
                            if c in df.columns])

      data = init_flux_data(df=df, fluxcol='FC', site_lat=47.478,
                            site_lon=8.364, utc_offset=1)

      data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})
      data = run_level31(data, gapfill_storage_term=True)

      data, sod = make_level32_detector(data)
      sod.flag_outliers_hampel_test(n_sigma=5.5, separate_day_night=True,
                                    showplot=False)
      sod.addflag()
      data = run_level32(data, outlier_detector=sod)

      data = run_level33_constant_ustar(data, thresholds=[0.30],
                                        threshold_labels=['CUT_50'],
                                        showplot=False)

      data = run_level41_mds(data, swin='SW_IN_T1_47_1_gfXG',
                             ta='TA_T1_47_1_gfXG', vpd='VPD_T1_47_1_gfXG')

      final_df = data.fpc_df

   The full pipeline including partitioning is in
   ``examples/flux/postprocessingchain/postprocessingchain_composable.py``.

   An older ``FluxProcessingChain`` class with methods such as
   ``level2_qualityflags()`` has been removed. The functions above replace it.

**Q: Is there a single call for the standard pipeline?**

A: Yes. Put the per-flux decisions into a ``FluxConfig`` and hand it to
   ``run_chain``:

   .. code-block:: python

      from diive.configs.exampledata import load_exampledata_parquet_lae_level1_30MIN
      from diive.flux.postprocessingchain import FluxConfig, init_flux_data, run_chain

      df = load_exampledata_parquet_lae_level1_30MIN().loc['2024-07':'2024-07']
      df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME')
                            if c in df.columns])

      cfg = FluxConfig(
          fluxcol='FC',
          ustar_thresholds=[0.30],
          ustar_labels=['CUT_50'],
          outlier_sigma_daytime=5.5,
          outlier_sigma_nighttime=5.5,
          level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}},
          gapfill_mds=True,
          gapfill_rf=False,
          gapfill_xgb=False,
          mds_swin='SW_IN_T1_47_1_gfXG',
          mds_ta='TA_T1_47_1_gfXG',
          mds_vpd='VPD_T1_47_1_gfXG',
      )

      data = init_flux_data(df=df, fluxcol='FC', site_lat=47.478,
                            site_lon=8.364, utc_offset=1)
      data = run_chain(data, cfg)

   ``run_chain`` picks fixed defaults for everything ``FluxConfig`` does not
   expose. Custom outlier logic, MDS tolerances and model hyperparameters are
   reachable only through the per-level functions.

**Q: Which timestamp convention does the flux post-processing chain need?**

A: Any of the three. ``init_flux_data`` shifts an index named
   ``TIMESTAMP_START`` or ``TIMESTAMP_END`` by half a time step to
   ``TIMESTAMP_MIDDLE`` and says so in the console. Potential radiation and the
   day/night flags are then computed at the middle of each averaging period,
   and every level and output uses ``TIMESTAMP_MIDDLE``. An index with another
   name is taken as the middle of the period and kept as it is. Your own frame
   is not changed. For a file with START or END timestamps, add them as columns
   with ``dv.times.format_timestamp``:

   .. code-block:: python

      out = data.fpc_df.copy()
      out['TIMESTAMP_END'] = dv.times.format_timestamp(out, convention='end',
                                                       fmt='%Y%m%d%H%M')

**Q: What data do I need for USTAR filtering?**

A: A friction velocity column. ``init_flux_data`` reads it under the name given
   by ``ustarcol``, which defaults to ``'USTAR'``, and the column has to exist at
   that point. Levels 3.1 and 3.2 have to have run first, ``run_level33_*``
   raises otherwise: filtering outlier-contaminated data biases what the
   threshold does.

   .. code-block:: python

      # Continues from a chain that has already run levels 2, 3.1 and 3.2.
      # The USTAR column is named once, at init_flux_data(..., ustarcol='USTAR').

      data = run_level33_constant_ustar(
          data,
          thresholds=[0.10, 0.18, 0.25],
          threshold_labels=['CUT_16', 'CUT_50', 'CUT_84'],
      )

   USTAR filtering applies to CO2, CH4 and N2O only. For H and LE pass
   ``thresholds=[0], threshold_labels=['CUT_NONE']``, which flags nothing and
   keeps the level ordering intact.

   To derive the thresholds from the data instead of supplying them, use
   ``run_level33_ustar_detection``, which also needs an air temperature and an
   incoming shortwave radiation column. It also takes known thresholds by
   percentile, ``thresholds={16: 0.10, 50: 0.18, 84: 0.25}``, and then labels
   the scenarios as for detected ones (``CUT_16``, ``CUT_50``, ``CUT_84``).

   By default, u* filtering removes day and night records below the threshold,
   as ONEFlux does. ``nighttime_only=True`` removes only nighttime records
   (SW_IN below 10 W m-2, or missing), as REddyProc does. It needs ``swin_col``.

   .. important::

      diive keeps the first record above the threshold after a period below it.
      ONEFlux removes that record too, because CO2 stored under the canopy can
      leave in one burst when turbulence returns. diive keeps it on purpose, to
      lose less data. Its filtered and gap-filled NEE therefore differ from
      ONEFlux's, and the REF selection can pick another percentile than ONEFlux
      (see below). Records without u* are removed, as in ONEFlux.

**Q: How do I detect the USTAR threshold from the data?**

A: ``dv.flux.UstarThresholdDetection`` bootstraps each calendar year and
   reports percentiles of the bootstrap thresholds. ``mode`` selects the method:

   ================  ============================================================
   ``mode``          Method
   ================  ============================================================
   ``'oneflux'``     Default. ONEFlux, as used for FLUXNET2015 and ICOS: moving
                     point (Papale et al. 2006) and change point (Barr et al.
                     2013) thresholds, 100 draws per method and year, pooled.
   ``'oneflux_mp'``  ONEFlux, moving point thresholds only.
   ``'oneflux_cp'``  ONEFlux, change point thresholds only.
   ``'reddyproc'``   REddyProc 1.3.4: moving point with its own seasons, 200
                     values per year (the estimate plus 199 resamples).
   ================  ============================================================

   .. code-block:: python

      import diive as dv

      df = dv.load_exampledata_parquet_lae()
      det = dv.flux.UstarThresholdDetection(
          df, nee_col='NEE_L3.1_L3.2_QCF_IRGA72', ta_col='TA_T1_47_1_gfXG_IRGA72',
          ustar_col='USTAR_IRGA72', swin_col='SW_IN_T1_47_1_gfXG_IRGA72',
          mode='oneflux')
      vut = det.run()  # one row per year, columns p16, p50, p84
      cut = det.get_cut_threshold()  # {'p16': ..., 'p50': ..., 'p84': ...}
      print(det.summary())

   The VUT (variable u* threshold) gives one threshold per year. In the ONEFlux
   modes the VUT of year Y pools the thresholds of the years Y-1, Y and Y+1,
   and the CUT (constant u* threshold) pools those of all years. ONEFlux
   reports a CUT only for 3 or more years. Each mode computes the percentiles
   as its reference software does: nearest rank for ONEFlux (p16, p50, p84),
   R quantile type 7 for REddyProc (p5, p50, p95).

   The change point method needs at least 4000 valid nighttime records in a
   year. With fewer, the year gets no change point thresholds, as in ONEFlux,
   and ``det.failures_`` gives the reason.

   ``UstarMovingPointDetection``, ``UstarChangePointDetection`` and
   ``UstarReddyProcDetection`` are the methods behind the modes. Use them
   directly to look at one year in detail. ``UstarBootstrapThresholds`` and
   ``UstarVekuriThresholdDetection`` are deprecated and will be removed. Use
   ``UstarThresholdDetection`` instead.

**Q: How do I get the REF threshold of ONEFlux (NEE_CUT_REF, NEE_VUT_REF)?**

A: ONEFlux gap-fills NEE filtered at 40 u* percentiles (1.25 to 98.75) and
   picks as REF the version most similar to all others, by model efficiency.
   In the chain, ``reference=True`` adds the 40 scenarios, MDS gap-fills
   them, and ``run_level41_ustar_reference`` selects the REF:

   .. code-block:: python

      data = run_level33_ustar_detection(
          data, ta_col='TA_1_1_1', swin_col='SW_IN_1_1_1', reference=True)
      data = run_level41_mds(data, swin='SW_IN_1_1_1', ta='TA_1_1_1',
                             vpd='VPD_kPa', mode='oneflux')
      data = run_level41_ustar_reference(data)
      print(data.levels.ustar_reference.result.summary())

   The REF series is added as ``..._CUT_REF_...`` (``VUT_REF`` with
   ``mode='vut'``). ``data.levels.ustar_reference`` holds the percentile and
   threshold it maps to and the REF of daily, weekly, monthly and yearly
   values. With ``mode='oneflux'`` in MDS the selection is the one ONEFlux
   makes. ``FluxConfig(ustar_reference=True)`` does the same in ``run_chain``.
   ``dv.flux.select_ustar_reference`` runs the selection on any set of
   gap-filled versions.

   MDS has to fill all 43 scenarios, because the selection compares them.
   Random Forest, XGBoost and NEE partitioning run afterwards only on the
   requested percentiles (``CUT_16``, ``CUT_50``, ``CUT_84``) and the REF
   scenario. ``scenarios=`` picks other ones.

   GPP and RECO get their own REF in ONEFlux (``GPP_NT_VUT_REF``,
   ``RECO_DT_CUT_REF``, ...): ONEFlux partitions all 40 versions and selects
   among them with the same model efficiency. After the NEE REF,
   ``run_level42_ustar_reference`` does this for one partitioning variant:

   .. code-block:: python

      data = run_level42_ustar_reference(
          data, method='nighttime', ta='TA_1_1_1', sw_in='SW_IN_1_1_1',
          ta_f='TA_1_1_1')
      rec = data.levels.partitioning_reference['nt_of']
      print(rec.results['GPP'].summary())

   It adds ``GPP_NT_OF_CUT_REF`` and ``RECO_NT_OF_CUT_REF``. The REF of
   daily to yearly values and the USTAR50 version, mean, standard error and
   percentiles across the versions (``GPP_NT_CUT_MEAN``, ``_SE``, ``_05`` to
   ``_95`` in FLUXNET) are in ``rec.results['GPP'].tables``. The step
   partitions the 40 versions itself, which takes about 40 times as long as
   one partitioning. ``FluxConfig(partition_reference=True)`` does the same
   in ``run_chain``, and ``dv.flux.select_partitioning_reference`` runs the
   selection on any set of partitioned versions. The selection equals
   ONEFlux's on the same versions, with one difference in the chain: ONEFlux
   leaves out the long gaps of the NEE REF selection of the other threshold
   type (CUT gaps for VUT and the other way round), the chain those of its
   own type.

   .. important::

      diive's REF equals ONEFlux's only for the same gap-filled versions.
      diive keeps the first record above the threshold after a period below it,
      ONEFlux removes it (see "What data do I need for USTAR filtering?"). In
      the checks against ONEFlux this alone changed the REF at some time
      resolutions in every case, even with ``mode='oneflux'`` in MDS.

**Q: Why are long gaps missing after MDS with mode='oneflux'?**

A: Since 2025, ONEFlux sets long gap-filled periods back to missing in its
   FLUXNET product. Where records filled with the poorest MDS quality (QC 3)
   run for more than 15 days, the fill is removed except for about 15 days
   next to the measured data. In the middle of the record this applies only
   to runs longer than 35 days. ``FluxMDS(mode='oneflux')`` and
   ``run_level41_mds(mode='oneflux')`` do the same by default. The other MDS
   modes keep every fill. To keep the long gaps filled, pass
   ``fill_long_gaps=True``:

   .. code-block:: python

      mds = dv.gapfilling.FluxMDS(df=df, flux='NEE', swin='SW_IN', ta='TA',
                                  vpd='VPD', mode='oneflux', fill_long_gaps=True)

   ``FluxConfig(mds_fill_long_gaps=True)`` does the same in ``run_chain``.
   ``fill_long_gaps=False`` removes long gaps in the other modes too.
   ``mds.long_gap_mask_`` shows the removed records, and
   ``mds.get_gapfilled_target(full=True)`` gives the series with the long
   gaps filled. ``dv.gapfilling.oneflux_long_gap_mask`` applies the rule to
   any QC series.

   In the chain, the REF selection and the NEE partitioning work on the
   filled long gaps, as in ONEFlux. Only the output columns lose them: the
   NEE, GPP and RECO of each u* scenario lose the long gaps of the MDS NEE of
   that scenario, and the REF series those of the REF scenario. Daily,
   weekly, monthly and yearly GPP and RECO REF values are missing when their
   period holds a removed record. ONEFlux's gap-filling steps (``gf_mds``,
   ``nee_proc``) fill every gap, so compare with them using
   ``fill_long_gaps=True``.

**Q: Why does diive give a different USTAR threshold than ONEFlux or REddyProc?**

A: With the same input data it should not. The ONEFlux modes reproduce
   ONEFlux 1.3.7, and ``mode='reddyproc'`` reproduces REddyProc 1.3.4. Check
   these points first:

   - Input. ONEFlux reads its yearly input files, written with 6 significant
     digits. diive rounds the input the same way. NEE must be after outlier
     removal and before u* filtering.
   - Random draws. diive seeds the bootstrap (``random_state=42``), so a run
     can be repeated, but its draws are not those of ONEFlux.
     ``random_state='oneflux'`` draws the change point resamples from the same
     random stream as ONEFlux, so the change point thresholds are identical.
     ONEFlux seeds the moving point draws with the clock, so those can never
     be repeated exactly.
   - REF. diive selects REF as ONEFlux does (``reference=True``), but its u*
     filter keeps the first record above the threshold after a period below
     it, and ONEFlux removes it. That changes the gap-filled versions and can
     change the REF percentile.

**Q: How do I get results out of the chain?**

A: ``data.fpc_df`` is the working dataframe, everything the chain produced is a
   column in it. The lookup helpers give you the column names:

   .. code-block:: python

      cols = data.gapfilled_cols()
      # {'mds': {'CUT_50': 'NEE_L3.1_L3.3_CUT_50_QCF_gfMDS'}}

      gapfilled = data.fpc_df[cols['mds']['CUT_50']]

      # the filtered flux per USTAR scenario, before gap-filling
      after_l33 = data.levels.filteredseries_level33_qcf['CUT_50']

      print(data.summary())  # data availability per level, day and night

   ``data.partitioned_cols()`` does the same for the L4.2 GPP and RECO columns.
   The fitted objects sit in ``data.levels``, for example
   ``data.levels.level41_mds['CUT_50']``. After Level 3.3 ``data.filteredseries``
   is ``None``, because with several USTAR scenarios there is no single filtered
   series. Access those per scenario.

**Q: How do I partition NEE into GPP and RECO?**

A: ``dv.flux.PartitioningNEE`` selects one of four ports with two switches:
   ``method='nighttime'`` (Reichstein et al. 2005) or ``'daytime'`` (Lasslop et
   al. 2010), and ``mode='oneflux'`` (the default, as used by ICOS and
   FLUXNET2015) or ``'reddyproc'``. Each combination needs its own inputs.
   ``dv.flux.partitioning.partitioning_inputs(method, mode)`` lists them:

   .. code-block:: python

      import diive as dv

      df = dv.load_exampledata_parquet()
      part = dv.flux.PartitioningNEE(
          nee=df['NEE_CUT_REF_orig'], method='daytime', mode='oneflux',
          ta=df['Tair_orig'], sw_in=df['Rg_orig'], ta_f=df['Tair_f'],
          sw_in_f=df['Rg_f'], vpd=df['VPD_f'], vpd_in_kpa=False)  # VPD_f in hPa
      part.run()
      gpp = part.gpp  # GPP_DT_OF, part.results holds all columns

   Inside the chain, ``run_level42_partitioning`` does the same per USTAR
   scenario, and ``FluxConfig(partition_method=..., partition_mode=...)``
   switches it on in ``run_chain``. The nighttime method needs a gap-filled NEE
   from Level 4.1.

Debugging and performance
=========================

**Q: SHAP importance values keep changing between runs**

A: Expected, they move by roughly 5 to 10 percent. Pin ``random_state`` if you
   need a reproducible run, and use ranges rather than equality in tests:

   .. code-block:: python

      # good, allows the natural variability
      self.assertGreater(importance, 0.5)
      self.assertLess(importance, 0.9)

      # bad, too strict
      self.assertEqual(importance, 0.7234567)

**Q: Feature reduction is removing too many features**

A: ``reduce_features()`` adds a random benchmark column, computes SHAP
   importances, and rejects every feature whose importance is at or below
   ``random_importance + k * random_sd``, where ``k`` is
   ``shap_threshold_factor``. Lower it to keep more features:

   .. code-block:: python

      import diive as dv

      model = dv.gapfilling.XGBoostTS(input_df=df_engineered,
                                      target_col='NEE_CUT_REF_orig',
                                      n_estimators=20, random_state=42, verbose=0)
      model.reduce_features(shap_threshold_factor=0.3)  # default is 0.5
      model.run()

      print(model.accepted_features_)
      print(model.rejected_features_)

   ``model.results.feature_importances_reduction`` holds the SHAP table as it
   stood before anything was dropped, including the ``.RANDOM`` benchmark. It is
   the only view that carries the benchmark, so it is what to look at when a
   feature was dropped and you want to know why.

**Q: Training is taking too long**

A: Reduce the number of trees, and cap the rows SHAP has to explain. TreeSHAP
   cost is linear in the number of rows, and it is often the larger half of the
   runtime:

   .. code-block:: python

      import diive as dv

      model = dv.gapfilling.RandomForestTS(
          input_df=df_engineered,
          target_col='NEE_CUT_REF_orig',
          n_estimators=50,        # fewer trees
          n_jobs=-1,              # all cores
          shap_max_rows=10_000,   # seeded subsample for the SHAP pass
      )

   ``shap_max_rows`` leaves predictions and scores untouched. It only changes
   which rows the importances are estimated from, and the ranking converges long
   before the full record is used.

**Q: I am getting memory errors**

A: Cut the feature count or the record length. Every feature engineering stage
   multiplies the number of columns:

   .. code-block:: python

      import diive as dv

      df_small = df[::4]  # every 4th record

      engineer = dv.gapfilling.FeatureEngineer(
          target_col='NEE_CUT_REF_orig',
          features_lag=[-1, 1],    # fewer lags
          features_rolling=[12],   # fewer windows
          features_stl=False,      # STL is the expensive stage
      )

**Q: There is too much (or too little) console output**

A: Output goes through diive's Rich console, controlled globally:

   .. code-block:: python

      import diive as dv

      dv.set_verbosity(0)  # silent
      dv.set_verbosity(1)  # errors and warnings only
      dv.set_verbosity(2)  # progress, the default
      dv.set_verbosity(3)  # debug

   Most classes also take their own ``verbose`` argument, which overrides the
   global level for that object.

**Q: Plots are not showing in Jupyter notebooks**

A: Set the matplotlib backend in the first cell:

   .. code-block:: python

      %matplotlib inline
      import matplotlib.pyplot as plt

Examples and documentation
==========================

**Q: Where are the examples?**

A: In the ``examples/`` folder of the repository, 116 scripts sorted by domain:
   ``analysis``, ``events``, ``features``, ``fits``, ``flux``, ``gapfilling``,
   ``io``, ``preprocessing``, ``times``, ``visualization``. They are plain
   standalone Python files, so clone the repository, edit them, and run them:

   .. code-block:: bash

      cd diive
      uv run python examples/gapfilling/gapfill_randomforest.py

   ``examples/CATALOG.md`` lists all of them with a one-line description. The
   rendered versions are in the example gallery of this documentation.

**Q: Can I run all examples at once?**

A: There is a runner:

   .. code-block:: bash

      uv run python examples/run_all_examples.py

   It runs all 116 of them and several take minutes, so expect a long wall time.

**Q: The example does not cover my use case**

A: Check :ref:`Getting Started <getting_started>` for the common workflows, and
   ``examples/COOKBOOK.md`` for task-oriented recipes. If that is not enough,
   open a discussion on GitHub.

Getting help
============

- **Documentation:** https://diive.readthedocs.io/
- **GitHub issues:** https://github.com/holukas/diive/issues (bug reports)
- **Discussions:** https://github.com/holukas/diive/discussions (questions)
- **PyPI:** https://pypi.org/project/diive/ (package info)
- **Contributing:** see :ref:`Contributing <contributing>`
