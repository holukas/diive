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

A: Yes. The installation steps are the same on all three systems.

**Q: Is there a graphical user interface?**

A: Yes, a PySide6 desktop app. Install it with the optional ``gui`` extra and
   start it with ``diive-gui``:

   .. code-block:: bash

      python -m pip install "diive[gui]"
      diive-gui

   On Windows, each release also includes the app as a program that runs
   without Python. See :doc:`installation`.

   The app only calls the functions of the library. Thus you can also do all
   steps of the app in a Python script.

Data and loading
================

**Q: How do I load my own data?**

A: You can use each pandas DataFrame with a datetime index. Read the data as
   you like:

   .. code-block:: python

      import pandas as pd

      df = pd.read_csv('mydata.csv', index_col=0, parse_dates=True)

   ``pd.read_excel`` also works. It needs the ``openpyxl`` package, and diive
   does not install this package.

   diive reads parquet files directly. It also has readers for frequent file
   formats of flux systems and loggers:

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
   - a regular time resolution of one day or finer, for example 30 min, hourly or
     daily (diive does not support monthly, weekly and yearly records yet),
   - the same UTC offset for every timestamp (see below),
   - string column names and numeric values.

   ``TimestampSanitizer`` puts your index into this form. It sorts the index,
   removes duplicates and NaT, and fills date gaps, so that the index is
   continuous. By default, it changes the timestamp to the middle of the
   averaging period:

   .. code-block:: python

      import pandas as pd
      import diive as dv

      idx = pd.date_range('2024-06-01 00:30', periods=96, freq='30min',
                          name='TIMESTAMP_END')
      df = pd.DataFrame({'TA': range(96)}, index=idx)

      df = dv.times.TimestampSanitizer(data=df, nominal_freq='30min').get()
      print(df.index.name)  # TIMESTAMP_MIDDLE

**Q: Which UTC offset do the timestamps need?**

A: Any offset, if all timestamps of the dataset use it. diive uses the
   timestamps as they are. You give the offset: ``utc_offset`` in the functions
   that need it (for example the day/night split and the potential radiation),
   or **Settings > Project settings** in the desktop app. Set it to the offset
   of your data, for example 1 for UTC+01:00 or 2 for UTC+02:00.

   In some datasets the offset changes, for example when the clock of a logger
   changes between winter time and summer time. Such timestamps do not fit one
   regular time grid. Change them to one offset first:

   .. code-block:: python

      # Time-zone-aware index, e.g. Europe/Zurich, to UTC+01:00 throughout
      df.index = (df.index.tz_convert('UTC') + pd.Timedelta(hours=1)).tz_localize(None)

**Q: How do I load diive's example data?**

A: The loaders are in ``diive.configs.exampledata``. Two of them are also
   directly on ``dv``. The loaders have no arguments. Each loader loads one
   example file that comes with diive:

   .. code-block:: python

      import diive as dv

      df = dv.load_exampledata_parquet()  # CH-DAV, 2013-2022, 30-min

   To see all of them:

   .. code-block:: python

      from diive.configs import exampledata

      print([n for n in dir(exampledata) if n.startswith('load_exampledata')])

   The two most frequently used loaders are ``load_exampledata_parquet``
   (CH-DAV half-hourly fluxes and meteo) and
   ``load_exampledata_parquet_lae_level1_30MIN`` (CH-LAE EddyPro output, the
   input that the flux post-processing chain needs).

**Q: My data has gaps (NaN values). Should I fill them before outlier detection?**

A: No. Use the data as it is. The outlier tests can use data with NaN. The
   usual sequence is:

   1. detect and remove outliers,
   2. engineer features,
   3. train a gap-filling model,
   4. fill the gaps.

Gap-filling and feature engineering
===================================

**Q: What is the difference between the gap-filling methods?**

A: Some methods train a model, and some do not. They also need different
   input:

   ======================== ======== ======================================= ==============================
   Method                   Training Features                                Use case
   ======================== ======== ======================================= ==============================
   ``RandomForestTS``       yes      engineered features                     random forest (scikit-learn)
   ``XGBoostTS``            yes      engineered features                     main method of the flux chain
   ``SWINGapFillerXGBoost`` yes      SW_IN_POT, timestamps, opt. drivers     incoming shortwave radiation
   ``FluxMDS``              no       meteorological similarity               fluxes, ONEFlux-compatible
   ``linear_interpolation`` no       none                                    short gaps only
   ======================== ======== ======================================= ==============================

   All of them are in ``dv.gapfilling``. In the flux post-processing chain,
   XGBoost is the main gap-filling method (``FluxConfig.gapfill_main='xgb'``).
   The presets ``'oneflux-1.3.7'`` and ``'reddyproc-1.3.4'`` use MDS. Use MDS
   when your results must be comparable to FLUXNET or ONEFlux. With
   ``mode='oneflux'``, MDS reproduces the ONEFlux gap-filling bit for bit.
   ``mode='reddyproc'`` follows REddyProc. The default ``mode='diive'`` uses
   the rules of ONEFlux, with the symmetric mean of Vekuri et al. (2023) by
   day.

**Q: How do I choose feature engineering parameters?**

A: Start with the defaults, then change them. Each stage is off until you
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

   ``target_col`` is necessary. Its only function is to keep the target out of
   the features. The names of the engineered columns are
   ``.{col}_TYPE{detail}``, for example ``.Tair_f_POL2``.

   :ref:`Getting Started <getting_started>` shows a full example.

**Q: Can I use pre-engineered features with more than one model?**

A: Yes, this is the function of ``FeatureEngineer``. Make the features one
   time, then give the same frame to all models:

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

A: ``results.scores_traintest``. This is the held-out score, on test records
   that the model did not use for training. ``results.scores`` is the in-sample
   score: the final model predicts all complete rows, also its own training
   rows. Thus this score is too good.

   By default (``test_split='gaps'``), the test records are artificial gaps
   with the lengths of the real gaps of the target. The score then gives the
   error for gaps that are similar to the real gaps.
   ``scores_traintest_by_class_`` gives it per gap length and for day and
   night. In the flux chain, use ``report_traintest_scores_by_gap_length``.

   With ``test_split='random'``, the test records are a random part of the
   complete records, as in diive 0.92 and earlier. The measured neighbours of
   most test records are then in the training data. Thus the score is better
   than the score for real gaps. At 8 test sites, the RMSE of XGBoost was 1 %
   to 23 % lower with a random split, median 10 %.

**Q: How do I describe the gap-filling test in a paper?**

A: With the default ``test_split='gaps'``, you can change this text for your
   paper:

   .. code-block:: text

      Gap-filling performance was evaluated on artificial gaps that held 25 % of
      the measured records. The gap lengths were drawn from the observed gaps of
      the site (Irvin et al., 2021), and the records in the artificial gaps were
      not used for training. We report RMSE and bias for daytime and nighttime
      separately and by gap length (Moffat et al., 2007).

   Irvin et al. (2021): https://doi.org/10.1016/j.agrformet.2021.108528.
   Moffat et al. (2007): https://doi.org/10.1016/j.agrformet.2007.08.011.

**Q: Why do two runs give different R2 scores on the same data?**

A: Three sources of variation cause this. The largest is first:

   - the split into training and test records, drawn again in each run
   - the model (bootstrapping of the random forest, subsampling of XGBoost)
   - the SHAP importances, calculated on a subsample when you set
     ``shap_max_rows``

   To make a run reproducible, set ``random_state`` of the model:

   .. code-block:: python

      import diive as dv

      model = dv.gapfilling.RandomForestTS(
          input_df=df_engineered,
          target_col='NEE_CUT_REF_orig',
          random_state=42,
      )

   ``np.random.seed()`` does not do this. scikit-learn and XGBoost use their
   own random state.

Outlier detection
=================

**Q: Which outlier detection method should I use?**

A: This depends on the type of outlier:

   - ``AbsoluteLimits``: fixed physical limits, for example air temperature
     between -50 and 50 degrees C.
   - ``Hampel``: finds spikes with a rolling median and the MAD (median
     absolute deviation).
   - ``LocalSD``: local standard deviation around a rolling median.
   - ``zScore`` / ``zScoreRolling`` / ``zScoreIncrements``: z-scores of all
     data, in a rolling window, or of the increments between records.
   - ``LocalOutlierFactor``: finds records in regions of low density.
   - ``ManualRemoval`` / ``TrimLow``: removes known bad periods, and removes
     the low end of the distribution.
   - ``NegativeNighttime`` / ``NegativeNights``: removes negative fluxes at
     night, per record or per night.

   All of them are in ``dv.outliers``. Start with ``AbsoluteLimits`` to remove
   the physically impossible values. Then use ``Hampel`` for spikes.

**Q: How do I chain several outlier detection methods?**

A: Use ``StepwiseOutlierDetection``. It is not on the ``dv`` namespace, so
   import it from its module. Each test runs on the records that the earlier
   tests kept. ``addflag()`` accepts a test:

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

   ``examples/preprocessing/outlier_detection/`` has complete scripts.

**Q: Why is Hampel not flagging my outliers?**

A: ``n_sigma`` sets the sensitivity. The default of 5.5 flags only clear
   outliers. With a lower value, the test flags more records:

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

   Two notes about the arguments. The test takes a *Series*, not a DataFrame
   and a column name. ``lat``, ``lon`` and ``utc_offset`` are necessary only
   when ``separate_day_night=True``. The old arguments ``dfin=``, ``col=`` and
   ``site_lat=`` now cause an error that gives the new argument.

   With ``separate_day_night=True``, you can set ``n_sigma_daytime`` and
   ``n_sigma_nighttime`` separately. If you do not set them, both use
   ``n_sigma``.

Visualization
=============

**Q: How do I create a time series plot?**

A: ``dv.plotting.TimeSeries`` takes one Series. A plot class works in two
   steps. The constructor takes only the data. ``plot()`` takes the style and
   the axes:

   .. code-block:: python

      import matplotlib.pyplot as plt
      import diive as dv

      df = dv.load_exampledata_parquet().loc['2022-06':'2022-07']

      fig, ax = plt.subplots(figsize=(14, 5))
      dv.plotting.TimeSeries(series=df['NEE_CUT_REF_orig']).plot(ax=ax)
      plt.show()

   With ``plot(ax=None)``, the class makes its own figure.
   ``examples/visualization/`` shows the other plot types.

**Q: How do I save a plot?**

A: Give your own axes to ``plot()``, then save the figure of the axes:

   .. code-block:: python

      import matplotlib.pyplot as plt
      import diive as dv

      df = dv.load_exampledata_parquet().loc['2022-06':'2022-07']

      fig, ax = plt.subplots(figsize=(14, 5))
      dv.plotting.TimeSeries(series=df['NEE_CUT_REF_orig']).plot(ax=ax)
      fig.savefig('myplot.png', dpi=300, bbox_inches='tight')

**Q: Can I customize plot colors and styles?**

A: Use ``FormatStyle`` for the title, labels, units, fonts, colors, grid and
   legend. The arguments for the data, for example ``color``, ``cmap`` and
   ``marker``, stay on ``plot()``:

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

   ``FormatStyle()`` without arguments gives the diive style. Each field that
   you do not set uses the standard theme. ``TimeSeries.plot()`` without
   ``format_style`` uses its own default style: white, open frame, light
   horizontal grid lines and the title on the left. After the plot, you can
   also change the axes with matplotlib.

Flux processing
===============

**Q: What is the flux post-processing chain?**

A: The post-processing of Swiss FluxNet for eddy covariance data, in six
   levels:

   - **L2**: quality flags from the EddyPro output
   - **L3.1**: storage term (``FC`` plus storage term gives ``NEE``)
   - **L3.2**: outlier removal
   - **L3.3**: USTAR filter
   - **L4.1**: gap-filling (XGBoost as the main method, MDS, random forest)
   - **L4.2**: partitioning of NEE into GPP and RECO (optional)

   Each level is a function. It takes a ``FluxLevelData`` container and gives a
   new container. No function changes its input. Thus you can start a
   different branch from each level:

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

   ``examples/flux/postprocessingchain/postprocessingchain_composable.py``
   shows the full chain, with the partitioning. :doc:`flux_postprocessing`
   explains the methods of each level.

   The old ``FluxProcessingChain`` class, with methods such as
   ``level2_qualityflags()``, is removed. The functions above replace it.

**Q: Is there a single call for the standard pipeline?**

A: Yes. Put the settings of each flux into a ``FluxConfig`` and give it to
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
          gapfill_main='mds',
          mds_swin='SW_IN_T1_47_1_gfXG',
          mds_ta='TA_T1_47_1_gfXG',
          mds_vpd='VPD_T1_47_1_gfXG',
      )

      data = init_flux_data(df=df, fluxcol='FC', site_lat=47.478,
                            site_lon=8.364, utc_offset=1)
      data = run_chain(data, cfg)

   For all settings that are not in ``FluxConfig``, ``run_chain`` uses fixed
   defaults. For your own outlier tests, the MDS tolerances and the model
   hyperparameters, use the functions of each level.

   ``run_chain(data, cfg, preset='oneflux-1.3.7')`` sets all method modes of a
   reference processing at one time. The presets are ``'diive'``,
   ``'oneflux-1.3.7'`` and ``'reddyproc-1.3.4'``. A field that you set to a
   value different from its default keeps your value.

   To run the chain without Python code, write a site file and use
   ``diive fluxchain run``. See :doc:`command_line`.

**Q: Which timestamp convention does the flux post-processing chain need?**

A: Each of the three. ``init_flux_data`` moves an index with the name
   ``TIMESTAMP_START`` or ``TIMESTAMP_END`` by half a time step to
   ``TIMESTAMP_MIDDLE``, and tells this in the console. The potential radiation
   and the day/night flags are then calculated at the middle of each averaging
   period. All levels and outputs use ``TIMESTAMP_MIDDLE``. An index with a
   different name counts as the middle of the period, and stays as it is. Your
   own frame does not change. For a file with START or END timestamps, add them
   as columns with ``dv.times.format_timestamp``:

   .. code-block:: python

      out = data.fpc_df.copy()
      out['TIMESTAMP_END'] = dv.times.format_timestamp(out, convention='end',
                                                       fmt='%Y%m%d%H%M')

**Q: What data do I need for USTAR filtering?**

A: A column with the friction velocity. ``init_flux_data`` reads it with the
   name in ``ustarcol`` (default ``'USTAR'``). The column must be in the data
   at that time. Levels 3.1 and 3.2 must run first. If not, ``run_level33_*``
   raises an error, because outliers in the data change the effect of the
   threshold.

   .. code-block:: python

      # Continues from a chain that has already run levels 2, 3.1 and 3.2.
      # The USTAR column is named once, at init_flux_data(..., ustarcol='USTAR').

      data = run_level33_constant_ustar(
          data,
          thresholds=[0.10, 0.18, 0.25],
          threshold_labels=['CUT_16', 'CUT_50', 'CUT_84'],
      )

   The USTAR filter applies only to CO2, CH4 and N2O. For H and LE, use
   ``thresholds=[0], threshold_labels=['CUT_NONE']``. This flags nothing and
   keeps the sequence of the levels. For CH4 and N2O, use the thresholds of the
   CO2 flux. The detection is only for a CO2 flux.

   To detect the thresholds from the data, use ``run_level33_ustar_detection``.
   It also needs a column with air temperature and a column with incoming
   shortwave radiation. It can also take known thresholds per percentile,
   ``thresholds={16: 0.10, 50: 0.18, 84: 0.25}``. It then gives the scenarios
   the same labels as detected thresholds (``CUT_16``, ``CUT_50``,
   ``CUT_84``).

   By default, the u* filter removes day and night records below the
   threshold, as ONEFlux does. ``nighttime_only=True`` removes only nighttime
   records (SW_IN below 10 W m-2, or missing), as REddyProc does. It needs
   ``swin_col``.

   .. important::

      diive keeps the first record above the threshold after a period below
      it. ONEFlux also removes that record, because CO2 stored below the
      canopy can go out in one burst when the turbulence starts again. diive
      keeps the record on purpose, so that less data is lost. Thus the
      filtered and gap-filled NEE of diive are different from those of
      ONEFlux, and the REF selection can select a different percentile (see
      below). Records without u* are removed, as in ONEFlux.

**Q: How do I detect the USTAR threshold from the data?**

A: ``dv.flux.UstarThresholdDetection`` bootstraps each calendar year and gives
   percentiles of the bootstrap thresholds. ``mode`` selects the method:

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
   modes, the VUT of year Y uses the thresholds of the years Y-1, Y and Y+1
   together. The CUT (constant u* threshold) uses those of all years. ONEFlux
   gives a CUT only for 3 or more years. Each mode calculates the percentiles
   as its reference software does: nearest rank for ONEFlux (p16, p50, p84),
   R quantile type 7 for REddyProc (p5, p50, p95).

   The change point method needs a minimum of 4000 valid nighttime records in
   a year. With fewer records, the year gets no change point thresholds, as in
   ONEFlux. ``det.failures_`` gives the reason.

   ``UstarMovingPointDetection``, ``UstarChangePointDetection`` and
   ``UstarReddyProcDetection`` are the methods of the modes. To look at one
   year in detail, use them directly. ``UstarBootstrapThresholds`` and
   ``UstarVekuriThresholdDetection`` are deprecated, and a later version will
   remove them. Use ``UstarThresholdDetection``.

**Q: How do I get the REF threshold of ONEFlux (NEE_CUT_REF, NEE_VUT_REF)?**

A: ONEFlux gap-fills NEE filtered at 40 u* percentiles (1.25 to 98.75). The
   REF is the version that is most similar to all other versions, by model
   efficiency. In the chain, ``reference=True`` adds the 40 scenarios, MDS
   gap-fills them, and ``run_level41_ustar_reference`` selects the REF:

   .. code-block:: python

      data = run_level33_ustar_detection(
          data, ta_col='TA_1_1_1', swin_col='SW_IN_1_1_1', reference=True)
      data = run_level41_mds(data, swin='SW_IN_1_1_1', ta='TA_1_1_1',
                             vpd='VPD_kPa', mode='oneflux')
      data = run_level41_ustar_reference(data)
      print(data.levels.ustar_reference.result.summary())

   The chain adds the REF series as ``..._CUT_REF_...`` (``VUT_REF`` with
   ``mode='vut'``). ``data.levels.ustar_reference`` holds the percentile and
   the threshold of the REF, and the REF of the daily, weekly, monthly and
   yearly values. With ``mode='oneflux'`` in MDS, the selection is the same as
   in ONEFlux. ``FluxConfig(ustar_reference=True)`` does the same in
   ``run_chain``. ``dv.flux.select_ustar_reference`` does the selection on
   each set of gap-filled versions.

   MDS must fill all 43 scenarios, because the selection compares them. Random
   forest, XGBoost and the NEE partitioning then run only on the requested
   percentiles (``CUT_16``, ``CUT_50``, ``CUT_84``) and the REF scenario. To
   select other scenarios, use ``scenarios=``.

   In ONEFlux, GPP and RECO get their own REF (``GPP_NT_VUT_REF``,
   ``RECO_DT_CUT_REF``, ...). ONEFlux partitions all 40 versions and selects
   one of them with the same model efficiency. After the NEE REF,
   ``run_level42_ustar_reference`` does this for one partitioning variant:

   .. code-block:: python

      data = run_level42_ustar_reference(
          data, method='nighttime', ta='TA_1_1_1', sw_in='SW_IN_1_1_1',
          ta_f='TA_1_1_1')
      rec = data.levels.partitioning_reference['nt_of']
      print(rec.results['GPP'].summary())

   It adds ``GPP_NT_OF_CUT_REF`` and ``RECO_NT_OF_CUT_REF``.
   ``rec.results['GPP'].tables`` holds the REF of the daily to yearly values,
   and the USTAR50 version, the mean, the standard error and the percentiles of
   all versions (``GPP_NT_CUT_MEAN``, ``_SE``, ``_05`` to ``_95`` in FLUXNET).
   The step partitions the 40 versions itself, so it takes about 40 times as
   long as one partitioning. ``FluxConfig(partition_reference=True)`` does the
   same in ``run_chain``. ``dv.flux.select_partitioning_reference`` does the
   selection on each set of partitioned versions.

   On the same versions, the selection is the same as in ONEFlux, with one
   difference in the chain. ONEFlux leaves out the long gaps of the NEE REF
   selection of the other threshold type (CUT gaps for VUT, and VUT gaps for
   CUT). The chain leaves out those of its own type.

   .. important::

      The REF of diive is the same as the REF of ONEFlux only for the same
      gap-filled versions. diive keeps the first record above the threshold
      after a period below it, and ONEFlux removes it (see "What data do I need
      for USTAR filtering?"). In the comparisons with ONEFlux, this difference
      alone changed the REF at some time resolutions in all cases, also with
      ``mode='oneflux'`` in MDS.

**Q: Why are long gaps missing after MDS with mode='oneflux'?**

A: Since 2025, ONEFlux sets long gap-filled periods back to missing in its
   FLUXNET product. This applies to runs of more than 15 days of records
   filled with the lowest MDS quality (QC 3). ONEFlux then removes the fill,
   but keeps about 15 days next to the measured data. In the middle of the
   data, this applies only to runs of more than 35 days.
   ``FluxMDS(mode='oneflux')`` and ``run_level41_mds(mode='oneflux')`` do the
   same by default. The other MDS modes keep all fills. To keep the long gaps
   filled, use ``fill_long_gaps=True``:

   .. code-block:: python

      mds = dv.gapfilling.FluxMDS(df=df, flux='NEE', swin='SW_IN', ta='TA',
                                  vpd='VPD', mode='oneflux', fill_long_gaps=True)

   ``FluxConfig(mds_fill_long_gaps=True)`` does the same in ``run_chain``.
   ``fill_long_gaps=False`` also removes long gaps in the other modes.
   ``mds.long_gap_mask_`` shows the removed records.
   ``mds.get_gapfilled_target(full=True)`` gives the series with the long gaps
   filled. ``dv.gapfilling.oneflux_long_gap_mask`` applies the rule to each QC
   series.

   In the chain, the REF selection and the NEE partitioning use the filled
   long gaps, as in ONEFlux. Only the output columns do not have them. The
   NEE, GPP and RECO of each u* scenario do not have the long gaps of the MDS
   NEE of that scenario. The REF series do not have those of the REF scenario.
   Daily, weekly, monthly and yearly REF values of GPP and RECO are missing
   when their period contains a removed record. The gap-filling steps of
   ONEFlux (``gf_mds``, ``nee_proc``) fill all gaps. Thus, to compare with
   them, use ``fill_long_gaps=True``.

**Q: Why does diive give a different USTAR threshold than ONEFlux or REddyProc?**

A: With the same input data, the thresholds are the same. The ONEFlux modes
   reproduce ONEFlux 1.3.7, and ``mode='reddyproc'`` reproduces REddyProc
   1.3.4. Check these points first:

   - Input. ONEFlux reads its yearly input files, written with 6 significant
     digits. diive rounds the input in the same way. NEE must be after the
     outlier removal and before the u* filter.
   - Random draws. diive sets a seed for the bootstrap (``random_state=42``).
     Thus you can repeat a run, but its draws are not those of ONEFlux.
     ``random_state='oneflux'`` draws the change point resamples from the same
     random stream as ONEFlux, so the change point thresholds are identical.
     ONEFlux uses the clock as the seed of the moving point draws. Thus nobody
     can repeat these draws exactly.
   - REF. diive selects the REF as ONEFlux does (``reference=True``). But its
     u* filter keeps the first record above the threshold after a period below
     it, and ONEFlux removes it. This changes the gap-filled versions and can
     change the REF percentile.

**Q: How do I get results out of the chain?**

A: ``data.fpc_df`` is the working DataFrame. All results of the chain are
   columns in it. The helper functions give the column names:

   .. code-block:: python

      cols = data.gapfilled_cols()
      # {'mds': {'CUT_50': 'NEE_L3.1_L3.3_CUT_50_QCF_gfMDS'}}

      gapfilled = data.fpc_df[cols['mds']['CUT_50']]

      # the filtered flux per USTAR scenario, before gap-filling
      after_l33 = data.levels.filteredseries_level33_qcf['CUT_50']

      print(data.summary())  # data availability per level, day and night

   ``data.partitioned_cols()`` does the same for the GPP and RECO columns of
   L4.2. The fitted objects are in ``data.levels``, for example
   ``data.levels.level41_mds['CUT_50']``. After Level 3.3,
   ``data.filteredseries`` is ``None``. With more than one USTAR scenario,
   there is no single filtered series. Use the series of each scenario.

   ``diive fluxchain run`` writes the results of a site file to a result folder. See
   :doc:`command_line`.

**Q: How do I partition NEE into GPP and RECO?**

A: ``dv.flux.PartitioningNEE`` selects the partitioning with two switches.
   ``method`` is ``'nighttime'`` (Reichstein et al. 2005) or ``'daytime'``
   (Lasslop et al. 2010). ``mode`` is ``'diive'`` (the default, ONEFlux with
   the fixes of diive), ``'oneflux'`` (as used by ICOS and FLUXNET2015) or
   ``'reddyproc'``. Each combination needs its own inputs.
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

   In the chain, ``run_level42_partitioning`` does the same for each USTAR
   scenario. ``FluxConfig(partition_method=..., partition_mode=...)`` switches
   it on in ``run_chain``. The nighttime method needs a gap-filled NEE from
   Level 4.1.

Debugging and performance
=========================

**Q: SHAP importance values keep changing between runs**

A: This is normal. They change by about 5 to 10 percent. For a reproducible
   run, set ``random_state``. In tests, use ranges, not equality:

   .. code-block:: python

      # good, allows the natural variation
      self.assertGreater(importance, 0.5)
      self.assertLess(importance, 0.9)

      # bad, too strict
      self.assertEqual(importance, 0.7234567)

**Q: Feature reduction is removing too many features**

A: ``reduce_features()`` adds a random benchmark column and calculates the SHAP
   importances. It rejects each feature with an importance at or below
   ``random_importance + k * random_sd``. ``k`` is ``shap_threshold_factor``.
   To keep more features, make it lower:

   .. code-block:: python

      import diive as dv

      model = dv.gapfilling.XGBoostTS(input_df=df_engineered,
                                      target_col='NEE_CUT_REF_orig',
                                      n_estimators=20, random_state=42, verbose=0)
      model.reduce_features(shap_threshold_factor=0.3)  # default is 0.5
      model.run()

      print(model.accepted_features_)
      print(model.rejected_features_)

   ``model.results.feature_importances_reduction`` holds the SHAP table before
   the reduction, with the ``.RANDOM`` benchmark. Only this table contains the
   benchmark. Thus, to find why a feature was removed, look at this table.

**Q: Training is taking too long**

A: Use fewer trees, and set a limit for the rows that SHAP explains. The time
   of TreeSHAP increases linearly with the number of rows. It is frequently more
   than half of the run time:

   .. code-block:: python

      import diive as dv

      model = dv.gapfilling.RandomForestTS(
          input_df=df_engineered,
          target_col='NEE_CUT_REF_orig',
          n_estimators=50,        # fewer trees
          n_jobs=-1,              # all cores
          shap_max_rows=10_000,   # seeded subsample for the SHAP pass
      )

   ``shap_max_rows`` does not change the predictions and scores. It changes
   only the rows that SHAP uses for the importances. The ranking becomes stable
   with much fewer rows than the full data.

**Q: I am getting memory errors**

A: Use fewer features or a shorter period. Each stage of the feature
   engineering multiplies the number of columns:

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

A: diive writes its output to a Rich console. One global setting controls it:

   .. code-block:: python

      import diive as dv

      dv.set_verbosity(0)  # silent
      dv.set_verbosity(1)  # errors and warnings only
      dv.set_verbosity(2)  # progress, the default
      dv.set_verbosity(3)  # debug

   Most classes also have their own ``verbose`` argument. It replaces the
   global level for that object.

**Q: Plots are not showing in Jupyter notebooks**

A: Set the matplotlib backend in the first cell:

   .. code-block:: python

      %matplotlib inline
      import matplotlib.pyplot as plt

Examples and documentation
==========================

**Q: Where are the examples?**

A: In the ``examples/`` folder of the repository: 117 scripts, sorted by topic
   (``analysis``, ``events``, ``features``, ``fits``, ``flux``, ``gapfilling``,
   ``io``, ``preprocessing``, ``times``, ``visualization``). Each script is a
   standalone Python file. Clone the repository, change the scripts and run
   them:

   .. code-block:: bash

      cd diive
      uv run python examples/gapfilling/gapfill_randomforest.py

   ``examples/CATALOG.md`` lists all of them, each with a short description.
   The example gallery of this documentation shows them with their output.

**Q: Can I run all examples at once?**

A: Yes, with a runner script:

   .. code-block:: bash

      uv run python examples/run_all_examples.py

   It runs all 117 scripts. Some scripts take minutes, so the full run takes
   a long time.

**Q: The example does not cover my use case**

A: Read :ref:`Getting Started <getting_started>` for the usual workflows, and
   ``examples/COOKBOOK.md`` for short solutions to frequent tasks. If you do
   not find an answer, open a discussion on GitHub.

Getting help
============

- **Documentation:** https://diive.readthedocs.io/
- **GitHub issues:** https://github.com/holukas/diive/issues (bug reports)
- **Discussions:** https://github.com/holukas/diive/discussions (questions)
- **PyPI:** https://pypi.org/project/diive/ (package info)
- **Contributing:** see :ref:`Contributing <contributing>`
