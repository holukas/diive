.. diive documentation master file

========
diive
========

**Data Integration and Interactive Visualization Engine**

diive is a Python library for the processing and analysis of time series, mainly of ecosystem
flux data. It starts from averaged data, for example the 30-minute output of EddyPro. It has
these parts:

- **Quality control.** Outlier tests (absolute limits, Hampel filter, local standard deviation,
  z-score, Local Outlier Factor, manual removal and more), and a combined quality flag.
- **Gap-filling.** Random forest, XGBoost, the MDS method (marginal distribution sampling) and
  linear interpolation. A feature engineering step makes the input of the machine learning
  models.
- **Flux post-processing.** The chain from Level 2 to Level 4.2 for eddy covariance fluxes:
  quality flags, storage term, outlier removal, USTAR filter, gap-filling and partitioning.
  A site file and the ``diive`` command run the full chain without Python code.
- **Plots.** Time series, heatmaps, diel cycles, histograms, scatter and ridgeline plots.
- **Analysis.** Correlation, trend and seasonal decomposition, gap statistics and other tools.
- **Desktop app.** A graphical user interface for most of these functions.

Quick links
===========

- :doc:`installation`: install the library and the desktop app
- :doc:`getting_started`: first steps with the library
- :doc:`examples`: example gallery (117 scripts)
- :doc:`flux_postprocessing`: methods of the flux post-processing chain
- :doc:`command_line`: run the chain from a site file with the ``diive`` command
- :doc:`ai_assistants`: use diive from an AI assistant (MCP server)
- :doc:`validation`: comparison with the reference codes ONEFlux and REddyProc
- :doc:`api_reference`: all public classes and functions

.. toctree::
   :maxdepth: 1
   :hidden:

   installation
   getting_started
   examples
   flux_postprocessing
   command_line
   ai_assistants
   validation
   api_reference
   contributing
   faq

Installation
============

Install the library from PyPI:

.. code-block:: bash

   python -m pip install diive

For the desktop app, install ``"diive[gui]"``. On Windows, you can also download the app as a
program that runs without Python. :doc:`installation` gives all options: conda, the optional
components and the development setup.

Quick example
=============

This example fills the gaps of one year of NEE with a random forest.

.. code-block:: python

   import diive as dv

   TARGET = 'NEE_CUT_REF_orig'

   # Load the bundled example data (CH-DAV, 30-minute records)
   df = dv.load_exampledata_parquet()
   df = df.loc['2020', [TARGET, 'Tair_f', 'VPD_f', 'Rg_f']].copy()

   # Create engineered features
   engineer = dv.gapfilling.FeatureEngineer(
       target_col=TARGET,
       features_lag=[-2, -1],
       features_rolling=[12, 24],
       vectorize_timestamps=True,
   )
   df_engineered = engineer.fit_transform(df)

   # Gap-fill with Random Forest
   model = dv.gapfilling.RandomForestTS(
       input_df=df_engineered,
       target_col=TARGET,
       n_estimators=100,
       random_state=42,
   )
   model.run(showplot_scores=False, showplot_importance=False)
   gapfilled = model.results.gapfilled
   print(f"R2 on the held-out test set: {model.results.scores_traintest['r2']:.3f}")

Next steps
==========

- For a first run of the library, read :ref:`Getting Started <getting_started>`.
- For more code, see the :ref:`Example Gallery <examples_gallery>`.
- For all classes and functions, see the :ref:`API Reference <api_reference>`.
- To work on diive, read :ref:`Contributing <contributing>`.

Support
=======

- Documentation: https://diive.readthedocs.io/
- Bug reports: https://github.com/holukas/diive/issues
- Questions: https://github.com/holukas/diive/discussions
- PyPI: https://pypi.org/project/diive/
