![](images/logo_diive1_256px.png)

[![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)](https://www.python.org/)
[![PyPI - Version](https://img.shields.io/pypi/v/diive?style=for-the-badge&color=%23EF6C00&link=https%3A%2F%2Fpypi.org%2Fproject%2Fdiive%2F)](https://pypi.org/project/diive/)
[![GitHub License](https://img.shields.io/github/license/holukas/diive?style=for-the-badge&color=%237CB342)](https://github.com/holukas/diive/blob/main/LICENSE)
[![Documentation](https://img.shields.io/readthedocs/diive?style=for-the-badge&color=%230066cc)](https://diive.readthedocs.io/)
[![PyPI Downloads](https://static.pepy.tech/badge/diive)](https://pepy.tech/projects/diive)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10884017.svg)](https://doi.org/10.5281/zenodo.10884017)

_**`diive` is being prepared for the v1.0 release.**_

# Time series processing for ecosystem data

`diive` is a Python library for processing time series of ecosystem measurements. The
[ETH Grassland Sciences group](https://gl.ethz.ch/) developed it for [Swiss FluxNet](https://www.swissfluxnet.ethz.ch/),
mainly to post-process eddy covariance fluxes: quality control, gap-filling, flux partitioning and plots.

`diive` can be used in three ways:

- **As a library** in your own Python code: `import diive as dv`.
- **As a desktop app** (`diive-gui`) for interactive work without writing code. For Windows, each
  [release](https://github.com/holukas/diive/releases/latest) includes a ready-to-run version that needs no Python.
- **With an AI assistant** such as Claude, through the local MCP server `diive-mcp` (extra `mcp`). See
  [AI assistants](https://diive.readthedocs.io/en/latest/ai_assistants.html).

`diive` works with averaged data, for example 30-minute values. For raw high-frequency (10 or 20 Hz) eddy covariance
data, such as wind rotation, flux detection limits and time lags, use [dyco](https://github.com/holukas/dyco).

[Installation](#installation) | [Documentation](https://diive.readthedocs.io/) | [Project overview](OVERVIEW.md) | [Examples](examples/README.md) |
[GUI manual](diive/gui/MANUAL.md) | [CHANGELOG](CHANGELOG.md) | [Releases](https://github.com/holukas/diive/releases)

---

## Quick start

After [installing](#installation) `diive`, load the bundled example data and plot it:

```python
import diive as dv

df = dv.load_exampledata_parquet()  # bundled multi-year record of 30-minute eddy covariance data

dv.plotting.TimeSeries(series=df['NEE_CUT_REF_f']).plot()
dv.plotting.HeatmapDateTime(series=df['NEE_CUT_REF_f']).plot()
```

Every plot works in two steps: the class takes the data, and `.plot()` takes the styling.

The [cookbook](examples/COOKBOOK.md) continues with six short workflows: load data, clean timestamps, remove outliers,
gap-fill, run the flux post-processing chain and make plots.

## Library overview

`import diive as dv` gives access to ten namespaces, one per topic. Each row links to runnable examples:

| Namespace        | Contents                                                                                                                                | Examples                                                                  |
|------------------|-----------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------|
| `dv.plotting`    | 19 plot types: time series, heatmaps, diel cycle, cumulative, ridgeline, scatter, hexbin, wind rose, footprint, 3-D surface and more    | [visualization/](examples/visualization/README.rst)                       |
| `dv.gapfilling`  | `RandomForestTS`, `XGBoostTS`, `SWINGapFillerXGBoost`, `FluxMDS`, linear interpolation, long-term variants, `FeatureEngineer`           | [gapfilling/](examples/gapfilling/README.rst)                             |
| `dv.flux`        | Flux post-processing chain (Levels 2 to 4.2), NEE partitioning, u* filtering, uncertainty, flux footprint                              | [flux/](examples/flux/README.rst)                                         |
| `dv.outliers`    | Eleven detection methods, including Hampel, z-score variants, local SD, local outlier factor and absolute limits                        | [outlier_detection/](examples/preprocessing/outlier_detection/README.rst) |
| `dv.corrections` | Offset corrections (measurement, radiation, relative humidity, wind direction), thresholds, missing values                             | [corrections/](examples/preprocessing/corrections/README.rst)             |
| `dv.qaqc`        | `FlagQCF` overall quality flag, EddyPro flags, meteo screening                                                                          | [qaqc/](examples/preprocessing/qaqc/README.rst)                           |
| `dv.analysis`    | Seasonal-trend decomposition, lagged correlation, grid aggregation, gap statistics, spectral analysis                                   | [analysis/](examples/analysis/README.rst)                                 |
| `dv.times`       | Timestamp checks and fixes, time resolution detection, resampling, date ranges                                                          | [times/](examples/times/README.rst)                                       |
| `dv.variables`   | Derived variables (VPD, potential radiation, day/night flags, air properties), feature engineering                                      | [features/](examples/features/README.rst)                                 |
| `dv.events`      | Event markers with dates, 0/1 flag columns, plot overlays                                                                               | [events/](examples/events/README.rst)                                     |

Reading and writing files is available directly on `dv` (`dv.load_parquet`, `dv.save_parquet`, `dv.ReadFileType`), see
[io/](examples/io/README.rst). The full list of names is in `diive.__all__` and in the `__all__` of each namespace.

## Main features

**Flux post-processing chain.** Takes fluxes from quality flags through gap-filling to NEE partitioning (Levels 2 to
4.2), following the [Swiss FluxNet processing chain](https://www.swissfluxnet.ethz.ch/index.php/data/ecosystem-fluxes/flux-processing-chain/).
`run_chain(data, config)` runs the standard workflow. The levels can also be called one by one, with full control over
each test, model setting and flag. Examples: [examples/flux/postprocessingchain/](examples/flux/postprocessingchain/)

**NEE partitioning.** Four methods, each ported from its reference code and checked against it: nighttime
(Reichstein et al. 2005) and daytime (Lasslop et al. 2010), each as in ONEFlux and as in REddyProc. `PartitioningNEE`
picks one with `method='nighttime'|'daytime'` and `mode='oneflux'|'reddyproc'`. The default is ONEFlux, the method used
by ICOS. Each method writes columns with its own suffix, so all four can sit in one table. Examples:
[examples/flux/partitioning/](examples/flux/partitioning/)

**Flux footprint.** `ffp_footprint` and `ffp_climatology` calculate the flux footprint prediction (FFP) of Kljun et
al. (2015), for a single record and as a climatology of many records, with the same results as the authors' Python
code. `FootprintPlot` maps the result. Please cite the paper when you use the footprint: Kljun, N., Calanca, P.,
Rotach, M. W., & Schmid, H. P. (2015). A simple two-dimensional parameterisation for Flux Footprint Prediction (FFP).
Geoscientific Model Development, 8(11), 3695-3713. https://doi.org/10.5194/gmd-8-3695-2015. Example:
[examples/flux/lowres/flux_footprint.py](examples/flux/lowres/flux_footprint.py)

**Gap-filling.** Random Forest and XGBoost models that use SHAP values to drop unimportant features, and an MDS
gap-filler that needs no training. By default, MDS follows the ONEFlux rules and adds the symmetric mean of Vekuri et
al. (2023). Two more modes reproduce the MDS of ONEFlux and of REddyProc. A feature engineer with 8 stages builds the inputs
for the machine-learning models. Examples: [examples/gapfilling/](examples/gapfilling/README.rst)

**Desktop app.** Provides the library functions in an interactive interface: plotting, data cleaning, gap-filling and flux tabs,
a guided post-processing chain, metadata for each variable with its processing history, and project folders
(`.diive`) that can be moved to another computer. On Windows, it also runs without Python, see
[Windows app](#windows-app-no-python-needed). Manual: [GUI manual](diive/gui/MANUAL.md)

![The diive desktop app showing the Overview tab: variable list, summary statistics, and linked time series, heatmap, cumulative, diel cycle and distribution panels](images/diive-gui_v0.91.0_20260820.png)

*The Overview tab in diive-gui v0.91.0 with ten years of half-hourly data. Selecting a variable on the left redraws all
panels. Zooming into one of the date panels updates the statistics and panels for the visible period.*

## Documentation

| Where                                                      | What                                                         |
|------------------------------------------------------------|--------------------------------------------------------------|
| [diive.readthedocs.io](https://diive.readthedocs.io/)      | Online documentation: API reference and example gallery      |
| [AI assistants](https://diive.readthedocs.io/en/latest/ai_assistants.html) | Connect Claude or another assistant to diive (MCP server) |
| [OVERVIEW.md](OVERVIEW.md)                                 | How library, desktop app, docs and packaging fit together    |
| [examples/COOKBOOK.md](examples/COOKBOOK.md)               | Six short workflows, the recommended starting point         |
| [examples/CATALOG.md](examples/CATALOG.md)                 | All 117 examples, sorted by task                             |
| [examples/EXAMPLE_DATASET.md](examples/EXAMPLE_DATASET.md) | The bundled example dataset (37 variables)                   |
| [diive/gui/MANUAL.md](diive/gui/MANUAL.md)                 | User manual of the desktop app                               |
| [diive/gui/README.md](diive/gui/README.md)                 | How the desktop app is built, for developers                 |
| [notebooks/README.md](notebooks/README.md)                 | Jupyter notebooks                                            |
| [packaging/README.md](packaging/README.md)                 | Building the standalone Windows app                          |
| [CONTRIBUTING.md](CONTRIBUTING.md)                         | Development setup, coding standards, testing                 |
| [CHANGELOG.md](CHANGELOG.md)                               | Version history                                              |

The examples are plain scripts in the repository (see the
[development setup](https://diive.readthedocs.io/en/latest/installation.html#development-setup)). The online example
gallery also offers each example as a Python file and as a Jupyter notebook to download. In a clone, run one with
`python`, or with `uv run python` in a uv setup:

```bash
python examples/visualization/plot_heatmap_datetime_basic.py
uv run python examples/gapfilling/gapfill_randomforest.py
```

## Installation

`diive` needs Python 3.12 or 3.13. For new Python users, the recommended way is to install
[Miniforge](https://conda-forge.org/download/) first. On Windows, open **Miniforge Prompt** from the Start menu. On
macOS and Linux, open a terminal.

### Library

```bash
conda create -n diive python=3.12
conda activate diive
python -m pip install diive
```

Conda creates an environment named `diive` with its own Python, and pip installs `diive` from PyPI into it. In a new
terminal, run `conda activate diive` first.

### Library and desktop app

```bash
conda create -n diive python=3.12
conda activate diive
python -m pip install "diive[gui]"
```

Start the desktop app with `diive-gui`. The desktop app is a large download. Keep the double quotes around
`"diive[gui]"`, because some shells need them.

### Windows app (no Python needed)

Each [release](https://github.com/holukas/diive/releases/latest) includes the desktop app for Windows as a zip file
(`diive-gui-...-win64.zip` under **Assets**). Download it, unzip it and start `diive-gui.exe` in the unzipped
folder. Nothing else needs to be installed. Windows may show a SmartScreen warning the first time, because the app is
not signed. Click **More info**, then **Run anyway**.

The app contains the same functions as `diive[gui]`. To use `diive` in your own Python code, install the library as
described above.

### More options

The [installation guide](https://diive.readthedocs.io/en/latest/installation.html) covers the development setup,
updates, Jupyter, the newest code from GitHub and solutions to common problems.

---

## Citation

Cite `diive` with the DOI [10.5281/zenodo.10884017](https://doi.org/10.5281/zenodo.10884017). This DOI always points to
the latest release, so add the version number you used:

```bibtex
@software{diive2026,
  author = {Hörtnagl, Lukas},
  title = {diive: Python library for time series processing},
  version = {0.92.0},
  year = {2026},
  doi = {10.5281/zenodo.10884017}
}
```

Replace `version` and `year` with the release you used.

## License

`diive` is released under the [GNU General Public License v3.0](LICENSE).

Some modules contain code ported from ONEFlux, REddyProc, the FFP footprint model of Kljun et al. (2015) and other projects. [NOTICE.md](NOTICE.md) gives their copyright notices and license texts.
