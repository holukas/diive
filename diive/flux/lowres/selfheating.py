"""
SELF-HEATING: OPEN-PATH IRGA CORRECTION
========================================

Correct open-path IRGA fluxes for sun-induced heating artifacts using closed-path scaling factors.

Part of the diive library: https://github.com/holukas/diive

Detailed explanation:

The method removes spurious CO2 flux measurements caused by sun-induced heating of open-path (OP)
instrument surfaces. This self-heating warms the air passing the sensor head, creating a low-density
thermal plume around the sampling volume. Since the OP-IRGA measures molar density, this plume
artificially lowers the measured CO2 concentration, resulting in a systematic, non-biological uptake
(negative flux) bias, especially prevalent during high solar radiation and low wind conditions.

The correction applies to CO2 fluxes (NEE, µmol m-2 s-1) only. Whether a self-heating correction
applies to the latent heat flux (LE) is unresolved in eddy covariance, so none is offered here.

The method first calculates an unscaled flux correction term (FCT_UNSC) based on boundary-layer
dynamics and instrument-specific thermal properties (e.g., sensible heat flux S or instrument
surface temperature TS). FCT_UNSC is proportional to the heat transfer from the instrument surfaces
to the air, which directly drives the artificial dilution.

Scaling and Final Application

    To apply the correction, FCT_UNSC is scaled using a scaling factor SF derived from a parallel
    measurement campaign with a (en)closed path IRGA.

1.  Reference: A co-located (en)closed-path (CP) IRGA, e.g. the LI-7200, which is largely
    immune to self-heating effects, serves as the "true" flux reference.
2.  Optimization: The scaling factor SF is determined by minimizing the difference between the CP
    reference flux and the OP flux corrected by FCT_UNSC * SF. In this implementation, the optimization
    is binned by a key environmental variable, such as USTAR friction velocity, and done separately for
    daytime and nighttime conditions.
3.  Final corrected OP flux: The final flux correction term (FCT) is calculated as FCT_UNSC * SF. This
    term is then added to the raw OP flux to produce the corrected measurement:

    Flux_OP_corr = Flux_OP_raw + FCT

The result is a corrected flux measurement.

References:
    (BUR06) Burba et al. (2006). Correcting apparent off-season CO2 uptake due
        to surface heating of an open path gas analyzer: Progress report
        of an ongoing study. 13.
    (JAR09) Järvi, L., Mammarella, I., Eugster, W., Ibrom, A., Siivola, E., Dellwik,
        E., Keronen, P., Burba, G., & Vesala, T. (2009). Comparison of net CO2
        fluxes measured with open- and closed-path infrared gas analyzers in
        an urban complex environment. 14, 16.
    (KIT17) Kittler et al. (2017). High-quality eddy-covariance CO2 budgets
        under cold climate conditions: Arctic Eddy-Covariance CO2 Budgets.
        Journal of Geophysical Research: Biogeosciences, 122(8), 2064–2084.
        https://doi.org/10.1002/2017JG003830

Abbreviations:

    Required variables and units:
        swin ... shortwave-incoming radiation (W m-2)
        ta ... ambient air temperature (°C)
        u ... horizontal wind speed (m s-1)
        ustar ... USTAR friction velocity (m s-1)
        qc ... CO2 molar density (µmol m-3)
        rho_a ... air density (kg m-3)
        rho_v ... water vapor density (kg m-3)
        c_p ... specific heat at constant pressure, air heat capacity (J K-1 kg-1)

    Newly calculated variables:
        ra ... aerodynamic resistance (s m-1)
        rho_d ... dry air density (kg m-3)
        k_air ... thermal conductivity of air (W m-1 K-1)
        ts ... bulk instrument surface temperature (°C), from BUR06/JAR09
        s ... sensible heat from all key instrument surfaces (W m-2), from BUR08
        fct_unsc ... unscaled flux correction term (flux units)
        fct_unsc_gf ... gap-filled unscaled flux correction term (flux units)
        fct ... flux correction term (flux units)
        sf ... scaling factor (unitless)

    Other:
        OP ... open-path
        CP ... enclosed-path
        wpl ... WPL-correction

"""
from dataclasses import dataclass
from typing import Literal, Optional

import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from diive.core.plotting.plotfuncs import style_context
from diive.core.utils.console import console as _console, info, detail, vspace, warn
from diive.variables import dry_air_density, aerodynamic_resistance
from diive.variables import DaytimeNighttimeFlag
from diive.preprocessing.outlier_detection.hampel import HampelDaytimeNighttime


@dataclass(frozen=True)
class ColumnConfig:
    """
    Configuration for column definitions related to flux and thermal properties.

    This class defines constant configurations for column names used in flux and
    thermal properties-related calculations. It organizes these columns by grouping
    similar properties and suffixes or prefixes they may require during computation.
    """
    class_var_group: str = 'GROUP_CLASSVAR'
    daytime: str = 'DAYTIME'
    air_thermal_conductivity: str = 'AIR_THERMAL_CONDUCTIVITY'
    aerodynamic_resistance: str = 'AERODYNAMIC_RESISTANCE'
    dry_air_density: str = 'DRY_AIR_DENSITY'
    t_instr_surface: str = 'TS'

    flux_corr_suffix: str = '_OP_CORR'
    fct_unsc: str = 'FCT_UNSC'
    # The suffix names the regressor that produced the column, as everywhere else in
    # diive, and `ScopPhysics._gapfill()` looks the column up under *this* name in the
    # gap-filler's output. So swapping the fixed XGBoost for another regressor raises
    # KeyError here instead of quietly shipping a mislabelled column, which is what the
    # previous 'FCT_UNSC_gfRF' did: an RF name on an XGBoost fill.
    fct_unsc_gf: str = 'FCT_UNSC_gfXG'
    fct: str = 'FCT'
    sf: str = 'SF'
    s: str = 'S'  # Sensible heat from all key instrument surfaces (W m-2) (BUR08)


class ScopPhysics:
    """
    Implements the physical modeling of instrument self-heating for open-path IRGAs.

    This class calculates the unscaled flux correction term (FCT_UNSC) by modeling
    the thermal exchange between instrument surfaces and the passing air.
    It accounts for boundary-layer dynamics and instrument-specific thermal properties
    to estimate how self-heating artificially dilutes gas density measurements.

    The physics engine supports multiple established methodologies, including
    BUR06, JAR09, and the detailed multi-surface approach of BUR08.

    Core Functionality:
    * **Surface Temperature Modeling**: Estimates bulk or multi-surface temperatures
      (Ts) based on ambient air temperature (Ta) and radiation-driven heating patterns.
    * **Aerodynamic Resistance**: Calculates 'ra' (s m-1) using wind speed and friction
      velocity to model heat transfer efficiency.
    * **Thermal Conductivity**: Computes temperature-dependent air thermal conductivity
      required for sensible heat flux modeling.
    * **Gap-Filling**: Fills gaps in the correction term with XGBoost on engineered
      features (lags, rolling windows, timestamp features) to ensure a continuous
      record. There is no Mean Diurnal Variation (MDV) stage here; MDV is used by
      `ScopApplicator` for the scaling factor.
    * **Outlier Detection**: Uses Hampel filtering to remove physical artifacts from
      aerodynamic resistance and unscaled flux terms.

    Key Outputs:
    * **FCT_UNSC**: The unscaled flux correction term in µmol m-2 s-1.
    * **FCT_UNSC_gfXG**: The gap-filled unscaled flux correction term, the same data
      as the `.fct_unsc_gf` attribute and under the same name. The `_gfXG` suffix
      names the regressor. Renamed in v0.91.0 from `FCT_UNSC_gfRF`, a leftover from
      an earlier Random Forest implementation; code indexing the old name must be
      updated.
    * **S**: Modeled sensible heat flux from instrument surfaces (W m-2).
    * **TS**: Estimated instrument surface temperature (°C).

    See Also:
        ScopOptimizer : Determine scaling factors from parallel IRGA measurements.
        ScopApplicator : Apply final flux correction using optimization results.

    Example:
        See `examples/flux/lowres/flux_selfheating.py` for complete self-heating
        correction workflow using ScopPhysics, ScopOptimizer, and ScopApplicator classes.
    """

    def __init__(self,
                 ta: pd.Series,
                 gas_density: pd.Series,
                 rho_a: pd.Series,
                 rho_v: pd.Series,
                 u: pd.Series,
                 c_p: pd.Series,
                 ustar: pd.Series,
                 lat: float,
                 lon: float,
                 utc_offset: int,
                 remove_outliers_method: Literal["fast", "separate"] = "fast"):
        """
        Args:
            ta: series, air temperature (°C)
            gas_density: series, molar density of the gas (µmol m-3)
            rho_a: series, air density (kg m-3)
            rho_v: series, water vapor density (kg m-3)          
            u: series, wind speed (m s-1)            
            c_p: series, air heat capacity, specific heat at constant pressure of ambient air (J K-1 kg-1)
            ustar: series, friction velocity (m s-1)
            lat: float, latitude of the site
            lon: float, longitude of the site
            utc_offset: int, UTC offset of the timestamp (hours)
            remove_outliers_method: str, method to remove outliers from the data
                Used for removing outliers in 'ra' and 'fct_unsc'.
        """
        self.ta = ta
        self.gas_density = gas_density
        self.rho_a = rho_a
        self.rho_v = rho_v
        self.u = u
        self.c_p = c_p
        self.ustar = ustar
        self.lat = lat
        self.lon = lon
        self.utc_offset = utc_offset
        self.remove_outliers_method = remove_outliers_method

        self.cols = ColumnConfig()

        # Detect daytime/nighttime from potential radiation (daytime=1, nighttime=0)
        dnf = DaytimeNighttimeFlag(timestamp_index=self.ta.index, nighttime_threshold=20,
                                   lat=self.lat, lon=self.lon, utc_offset=self.utc_offset)
        self.daytime = dnf.get_daytime_flag()
        self.swin_pot = dnf.get_swinpot()

        # Calculate aerodynamic resistance (ra) (s m-1)
        self.ra = self._calc_aerodynamic_resistance(u=self.u, ustar=self.ustar, rem_outliers=True)

        # Calculate dry air density (rho_d) (kg m-3)
        self.rho_d = dry_air_density(rho_v=rho_v, rho_a=rho_a)

        # Calculate thermal conductivity of air (required for BUR08) (k_air) (W m-1 K-1)
        self.k_air = self._calc_air_thermal_conductivity(ta=self.ta)

        # Calculated in .run()
        self.ts = pd.Series(name=self.cols.t_instr_surface)  # Bulk instrument surface temperature (BUR06, JAR09)
        self.S = pd.Series(name=self.cols.s)  # Sensible heat from all key instrument surfaces  (BUR08)
        self.fct_unsc = pd.Series(name=self.cols.fct_unsc)  # Unscaled flux correction term, produced by all methods
        self.fct_unsc_gf = pd.Series(name=self.cols.fct_unsc_gf)  # Unscaled flux correction term, gap-filled

        # Initialize BUR08 specific surfaces
        self.ts_top = None
        self.ts_bottom = None
        self.ts_spar = None

    def get_results(self) -> pd.DataFrame:
        """Return the self-heating physics results DataFrame."""
        frame = {
            self.cols.fct_unsc_gf: self.fct_unsc_gf,
            self.cols.fct_unsc: self.fct_unsc,
            self.cols.s: self.S,
            self.cols.t_instr_surface: self.ts,
            self.ta.name: self.ta,
            self.c_p.name: self.c_p,
            self.ra.name: self.ra,
            self.rho_a.name: self.rho_a,
            self.rho_d.name: self.rho_d,
            self.rho_v.name: self.rho_v,
            self.u.name: self.u,
            self.ustar.name: self.ustar,
            self.gas_density.name: self.gas_density,
            self.swin_pot.name: self.swin_pot,
            self.k_air.name: self.k_air,
            self.daytime.name: self.daytime,
        }
        return pd.DataFrame.from_dict(frame)

    def run(self, correction_method_base: Literal["JAR09", "BUR06", "BUR08"] = "JAR09",
            gapfill: bool = True):
        """Compute the self-heating correction (Burba/Jarvi physics)."""
        if correction_method_base == "BUR06":
            self.ts = self._estimate_surface_temp_bur06()
            self.fct_unsc = self._flux_correction_term_unscaled_jar09_bur06(ts=self.ts)
        elif correction_method_base == "JAR09":
            self.ts = self._estimate_surface_temp_jar09()
            self.fct_unsc = self._flux_correction_term_unscaled_jar09_bur06(ts=self.ts)
        elif correction_method_base == "BUR08":
            self.fct_unsc, self.S = self._flux_correction_term_unscaled_bur08()
        else:
            # Without this the chain just falls through, leaving fct_unsc as the
            # empty placeholder from __init__: run() completes without a word and
            # every consumer downstream sees an empty correction.
            raise ValueError(
                f"Unknown correction_method_base '{correction_method_base}'. "
                f"Expected one of: 'JAR09', 'BUR06', 'BUR08'.")

        self.fct_unsc.name = self.cols.fct_unsc

        # Remove outliers from unscaled flux correction term
        if self.remove_outliers_method == "fast":
            self.fct_unsc = self._remove_outliers_fast(series=self.fct_unsc)
        elif self.remove_outliers_method == "separate":
            self.fct_unsc = self._remove_outliers(series=self.fct_unsc)

        if gapfill:
            self.fct_unsc_gf = self._gapfill()

    def stats(self):
        """
        Prints a diagnostic summary of the physics calculation.
        Focuses on Data Coverage (Gap-Filling), Instrument Heating,
        and Correction Magnitude.
        """
        _console.print(f"\n{'=' * 65}")
        _console.print("SCOP PHYSICS DIAGNOSTICS (CO2)")
        _console.print(f"{'=' * 65}")

        # --- 1. DATA COVERAGE (XGBoost gap-filling) ---
        n_total = len(self.ta)
        n_raw = self.fct_unsc.count()
        n_final = self.fct_unsc_gf.count()
        n_filled = n_final - n_raw

        _console.print(f"1. DATA COVERAGE & GAP-FILLING")
        _console.print(f"{'-' * 30}")
        _console.print(f"   Total Timestamps       : {n_total:,}")
        _console.print(f"   Raw Physics Calculated : {n_raw:,}  ({n_raw / n_total:>6.1%})")
        _console.print(f"   Final Gap-Filled (GF)  : {n_final:,}  ({n_final / n_total:>6.1%})")
        _console.print(f"   -> Gap-filled (XGBoost): {n_filled:,}  ({n_filled / n_total:>6.1%})")

        # --- 2. HEATING EFFECT (Delta T) ---
        # The core physical assumption is that Ts > Ta due to radiation.
        if self.ts is not None and not self.ts.dropna().empty:
            delta_t = self.ts - self.ta

            # Filter for Daytime (when heating is relevant)
            day_mask = (self.daytime == 1)

            # Stats
            d_mean = delta_t.loc[day_mask].mean()
            d_max = delta_t.loc[day_mask].max()
            n_mean = delta_t.loc[~day_mask].mean()

            _console.print(f"\n2. INSTRUMENT SELF-HEATING (Ts - Ta)")
            _console.print(f"{'-' * 30}")
            _console.print(f"   Avg Daytime Heating    : {d_mean:+.2f} °C")
            _console.print(f"   Max Daytime Heating    : {d_max:+.2f} °C")
            _console.print(f"   Avg Nighttime Offset   : {n_mean:+.2f} °C")

        # --- 3. SENSIBLE HEAT FLUX (BUR08 Only) ---
        if not self.S.dropna().empty:
            s_day = self.S.loc[self.daytime == 1].mean()
            _console.print(f"\n   Modeled Sensible Heat (S) : {s_day:.1f} W m-2 (Daytime Avg)")

        # --- 4. CORRECTION MAGNITUDE (FCT_UNSC) ---
        # Units are always [µmol m-2 s-1] regardless of flux type in this class.
        _console.print(f"\n3. UNSCALED CORRECTION TERM (FCT_unsc)")
        _console.print(f"   (Units: µmol m-2 s-1)")
        _console.print(f"{'-' * 30}")

        # Group stats by Day/Night
        df_stat = pd.DataFrame({'FCT': self.fct_unsc_gf, 'Day': self.daytime})
        g = df_stat.groupby('Day')['FCT'].agg(['mean', 'std', 'min', 'max'])

        # Safely get rows (handle if missing day or night data)
        row_day = g.loc[1] if 1 in g.index else pd.Series(0, index=g.columns)
        row_night = g.loc[0] if 0 in g.index else pd.Series(0, index=g.columns)

        _console.print(
            f"   DAYTIME   : {row_day['mean']:+.4f} ± {row_day['std']:.4f}  [Range: {row_day['min']:.2f} to {row_day['max']:.2f}]")
        _console.print(
            f"   NIGHTTIME : {row_night['mean']:+.4f} ± {row_night['std']:.4f}  [Range: {row_night['min']:.2f} to {row_night['max']:.2f}]")

        # --- 5. DRIVERS OVERVIEW ---
        day_idx = self.daytime == 1
        swin_avg = self.swin_pot[day_idx].mean() if not self.swin_pot.isna().all() else 0
        u_avg = self.u[day_idx].mean() if not self.u.isna().all() else 0
        ra_avg = self.ra[day_idx].mean() if not self.ra.isna().all() else 0

        _console.print(f"\n4. KEY DRIVERS (Daytime Avg)")
        _console.print(f"{'-' * 30}")
        _console.print(f"   Radiation (SW_IN)      : {swin_avg:.0f} W m-2")
        _console.print(f"   Wind Speed (U)         : {u_avg:.2f} m s-1")
        _console.print(f"   Aero Resistance (Ra)   : {ra_avg:.1f} s m-1")

        _console.print(f"{'=' * 65}\n")

    def _gapfill(self):
        """
        Gap-fill unscaled flux correction term using XGBoostTS with engineered features.

        Creates temporal lag and rolling features to capture diurnal and synoptic patterns
        in the self-heating correction term. The drivers are air temperature, air heat
        capacity, air density, wind speed and USTAR.
        """
        from diive.core.ml.feature_engineer import FeatureEngineer
        from diive.gapfilling.xgboost_ts import XGBoostTS

        # Prepare input DataFrame with target and driver variables
        frame = {
            self.cols.fct_unsc: self.fct_unsc,
            self.ta.name: self.ta,
            self.c_p.name: self.c_p,
            self.rho_a.name: self.rho_a,
            self.u.name: self.u,
            self.ustar.name: self.ustar
        }
        # Drop rows missing a *driver*, never rows missing the target: the records
        # with no FCT_UNSC are precisely the gaps to be filled. A blanket dropna()
        # deleted them from the frame, so XGBoost reported "Filling 0 missing
        # records", returned the input unchanged, and the message below blamed
        # "insufficient drivers". It also made the lag/rolling features span the
        # removed rows, reaching across arbitrary time jumps.
        df_input = pd.DataFrame.from_dict(frame)
        drivers = [c for c in df_input.columns if c != self.cols.fct_unsc]
        df_input = df_input.dropna(subset=drivers)

        # Engineer features: temporal lags + rolling stats for diurnal/synoptic patterns
        engineer = FeatureEngineer(
            target_col=self.cols.fct_unsc,
            features_lag=[-1, 1],              # 30-min past/future context
            features_rolling=[12, 24],         # 6-hr and 12-hr rolling windows
            vectorize_timestamps=True,         # Capture diurnal cycle
            add_continuous_record_number=False
        )
        df_engineered = engineer.fit_transform(df_input)

        # Gap-fill with XGBoostTS (faster, handles non-linear patterns)
        xgb = XGBoostTS(
            input_df=df_engineered,
            target_col=self.cols.fct_unsc,
            verbose=True,
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1
        )
        xgb.trainmodel(showplot_scores=False, showplot_importance=False)
        xgb.fillgaps(showplot_scores=False, showplot_importance=False)

        # Report model performance metrics
        if hasattr(xgb, 'scores_'):
            info(f"\n    XGBoost Performance Metrics:")
            for metric_name, metric_value in xgb.scores_.items():
                if isinstance(metric_value, (int, float)):
                    info(f"      {metric_name}: {metric_value:.4f}")

        # One name for the lookup and the output: XGBoostTS names its gap-filled column
        # '{target}_gfXG', which is what ColumnConfig.fct_unsc_gf spells out, so the
        # emitted column and the returned series cannot disagree (see ColumnConfig).
        fct_gf = xgb.gapfilling_df_[self.cols.fct_unsc_gf].copy()
        fct_result = fct_gf.reindex(self.ta.index)

        # Report remaining gaps
        gaps_remaining = fct_result.isna().sum()
        if gaps_remaining > 0:
            info(f"    (i) XGBoost left {gaps_remaining} gaps (expected at edges with insufficient drivers)")

        return fct_result

    @staticmethod
    def _calc_air_thermal_conductivity(ta: pd.Series) -> pd.Series:
        """
        Calculates the thermal conductivity of air using a linear approximation.

        This method uses a linear approximation to estimate the thermal conductivity of air 
        for temperatures ranging from -50°C to 100°C. The calculation is based on the 
        temperature-dependent relationship where the thermal conductivity at 0°C is approximately 
        0.02425 W/m·K and increases by approximately 0.00007 W/m·K per degree Celsius.

        Args:
            ta (pd.Series): A pandas Series representing the air temperature in degrees Celsius.

        Returns:
            pd.Series: A pandas Series containing the calculated thermal conductivity of air (W m-1 K-1)
                corresponding to the input temperatures. 
        """
        # Linear approximation suitable for atmospheric range (-50 to 100 C)
        # k ~ 0.02425 at 0C, increasing by ~0.00007 per degree C
        k_air = 0.02425 + (0.00007 * ta)
        k_air.name = "AIR_THERMAL_CONDUCTIVITY"
        return k_air

    def _remove_outliers(self, series: pd.Series):
        ham = HampelDaytimeNighttime(
            series=series, n_sigma_daytime=5, n_sigma_nighttime=5, use_differencing=True,
            window_length=48 * 5, showplot=True, verbose=True,
            lat=self.lat, lon=self.lon, utc_offset=self.utc_offset)
        ham.calc(repeat=False)
        return ham.filteredseries

    def _calc_aerodynamic_resistance(self, u, ustar, rem_outliers: bool = False) -> pd.Series:
        # Aerodynamic resistance
        # ra: series, aerodynamic resistance (s m-1)
        ra = aerodynamic_resistance(u_ms=u, ustar_ms=ustar)
        if rem_outliers:
            if self.remove_outliers_method == "fast":
                ra = self._remove_outliers_fast(series=ra)
            elif self.remove_outliers_method == "separate":
                ra = self._remove_outliers(series=ra)
            else:
                raise ValueError(f"Unknown remove_outliers_method: {self.remove_outliers_method}")
        return ra

    @staticmethod
    def _remove_outliers_fast(series, plot_title: str = "X", n_sigmas: int = 5):
        """Remove outliers with Hampel filter, using running MAD (median absolute deviation)

        :param series: pandas.Series, data from which outliers are removed
        :param plot_title: Plot title
        :param n_sigmas:
        :return:
        pandas.Series with outliers removed
        """
        # n_sigmas = 4  # Number of sigmas for limits
        k = 1.4826  # Scale factor for Gaussian distribution
        window = 1440  # Rolling time window in number of records
        min_periods = 1  # Min number of records in window

        _series_rolling = series.rolling(window=window, min_periods=min_periods, center=True)
        _series_running_median = _series_rolling.median()
        _series_sub_winmed = series.sub(_series_running_median).abs()  # Data series minus median in time window
        _series_running_mad = _series_sub_winmed.rolling(window=window, min_periods=min_periods,
                                                         center=True).median().multiply(k)
        _diff_series_runmed = np.abs(series - _series_running_median)
        _diff_limit = _series_running_mad.multiply(n_sigmas)  # Limit

        _outliers_ix = _diff_series_runmed > _diff_limit
        series.loc[_outliers_ix] = np.nan  # Remove outliers from series (set to missing)
        return series

        # # Plot
        # figsize = (14, 5)
        # plt.figure()
        # series_orig.plot(figsize=figsize, title=f"{plot_title} BEFORE outlier removal");
        # plt.figure()
        # series.plot(title=f"{plot_title} AFTER outlier removal", figsize=figsize, label="series after outlier removal");
        # _diff_series_runmed.loc[~_outliers_ix].plot(
        #     label="absolute difference of: series - running median of series; for outlier detection")
        # _diff_limit.plot(label="limit from: series running MAD * number of sigmas")
        # _series_running_mad.plot(label="series running MAD (median absolute deviation)")
        # _series_running_median.plot(label="series running median")
        # plt.legend()
        # print(series.describe())

        # return series, series_orig

    def _flux_correction_term_unscaled_bur08(self) -> tuple[pd.Series, pd.Series]:
        """Calculate the unscaled flux correction term from per-surface heat (BUR08).

        Models the surface temperatures and sensible heat of the top window, the
        bottom window and the spar, and sums the heat into ``S``.

        Returns:
            Tuple ``(fct_unsc, S)``: the unscaled flux correction term
            (umol m-2 s-1) and the instrument sensible heat (W m-2).
        """

        # TOP OF WINDOW ---
        # Surface temperatures day/night
        # Calculate and then combine day and night temperatures
        _ts_bur08_day_top = 1.005 * self.ta + 0.24
        _ts_bur08_night_top = 1.008 * self.ta - 0.41
        ts_top = pd.Series(index=_ts_bur08_day_top.index)
        ts_top.loc[self.daytime == 1] = _ts_bur08_day_top  # Use daytime Ts in daytime data rows
        ts_top.loc[self.daytime == 0] = _ts_bur08_night_top  # Use nighttime Ts in nighttime data rows
        # Calculate sigma below top window
        l_top = 0.045  # Diameter of the detector housing (m)
        sigma_top = 0.0028 * np.sqrt(l_top / self.u) + (0.00025 / self.u) + 0.0045
        # Calculate top window sensible heat
        r_top = 0.0225  # Radius of the detector sphere (m)
        a = (r_top + sigma_top) * (ts_top - self.ta)
        b = r_top * sigma_top
        S_top = self.k_air * (a / b)

        # BOTTOM WINDOW ---
        # Surface temperatures day/night
        # Calculate and then combine day and night temperatures
        _ts_bur08_day_bottom = 0.944 * self.ta + 2.57
        _ts_bur08_night_bottom = 0.883 * self.ta + 2.17
        ts_bottom = pd.Series(index=_ts_bur08_day_bottom.index)
        ts_bottom.loc[self.daytime == 1] = _ts_bur08_day_bottom  # Use daytime Ts in daytime data rows
        ts_bottom.loc[self.daytime == 0] = _ts_bur08_night_bottom  # Use nighttime Ts in nighttime data rows
        # Calculate sigma above bottom window
        l_bottom = 0.065  # Diameter of the source housing (m)
        sigma_bottom = 0.004 * np.sqrt(l_bottom / self.u) + 0.004
        # Calculate bottom window sensible heat
        S_bottom = self.k_air * ((ts_bottom - self.ta) / sigma_bottom)

        # SPAR ---
        # Surface temperatures day/night
        # Calculate and then combine day and night temperatures
        _ts_bur08_day_spar = 1.01 * self.ta + 0.36
        _ts_bur08_night_spar = 1.01 * self.ta - 0.17
        ts_spar = pd.Series(index=_ts_bur08_day_spar.index)
        ts_spar.loc[self.daytime == 1] = _ts_bur08_day_spar  # Use daytime Ts in daytime data rows
        ts_spar.loc[self.daytime == 0] = _ts_bur08_night_spar  # Use nighttime Ts in nighttime data rows
        # Calculate sigma around spar
        l_spar = 0.005  # Diameter of the spar (m)
        sigma_spar = 0.0058 * np.sqrt(l_spar / self.u)
        # Calculate spar sensible heat
        r_spar = 0.0025  # Radius of the spar cylinder (m)
        a = ts_spar - self.ta
        b = r_spar * np.log((r_spar + sigma_spar) / r_spar)
        S_spar = self.k_air * (a / b)

        # Save specific surfaces to self for plotting
        self.ts_top = ts_top
        self.ts_top.name = "Ts_Top"

        self.ts_bottom = ts_bottom
        self.ts_bottom.name = "Ts_Bottom"

        self.ts_spar = ts_spar
        self.ts_spar.name = "Ts_Spar"

        # Calculate sensible heat from all key instrument surfaces
        S = S_bottom + S_top + 0.15 * S_spar  # W m-2

        # Calculate unscaled flux correction term
        # self.gas_density is in [µmol m-3]
        # Result fct_unsc is in [µmol m-2 s-1]
        #
        # The (1 + 1.6077 rho_v/rho_d) factor is part of the correction, not an
        # extra applied only by BUR06/JAR09: in Burba et al. (2008) the surface
        # heat fluxes are *added to the ambient sensible heat flux* (their Method
        # 4, S = rho*Cp*w'T'a + Sbot + Stop + 0.15*Sspar) and the total S enters
        # the WPL equation (1), where the sensible-heat term carries that factor.
        # Their poster gives the already-WPL-corrected form used here verbatim:
        #   Fc_new = Fct + (Sbot + Stop + Sspar)/(rho*Cp) * (qc/Ta) * (1 + 1.6077 rho_v/rho_d)
        # Omitting it made the choice of correction_method_base silently change
        # two things at once - the surface-temperature model and whether the
        # dilution factor applied at all (~1% at typical humidity).
        h2o_dilution = 1 + 1.6077 * (self.rho_v / self.rho_d)
        fct_unsc = (S / (self.rho_a * self.c_p)) * (self.gas_density / (self.ta + 273.15)) * h2o_dilution

        # print(f"Ts (BUR08), mean = {fct_unsc.mean():.2f}")
        return fct_unsc, S

    def _flux_correction_term_unscaled_jar09_bur06(self, ts: pd.Series) -> pd.Series:
        """
        Calculate unscaled flux correction term.
        Equation (8) in Burba et al. (2006), without the retained fraction ``fr``.
        Used by JAR09 and BUR06.

        Burba et al. (2006) Eq. 8 is::

            Fc_new = Fc + fr * (Ts - Ta) * qc / (ra * (Ta + 273.15)) * (1 + 1.6077 rho_v/rho_d)

        Two deliberate departures from that paper, both absorbed into the scaling factor
        that :class:`ScopOptimizer` fits against a reference instrument:

        1. **``fr`` is not computed.** In the paper it is the fraction of the instrument's
           sensible heat retained in the optical path, from boundary-layer thicknesses
           (their Eqs. 12-16; ~0.06 for a vertical LI-7500 on this dataset). A near-constant
           factor is exactly what a fitted scaling factor absorbs, so omitting it costs
           nothing here.
        2. **``ra`` is the bulk canopy resistance** ``u / ustar**2`` (Kittler et al. 2017,
           after Stull 1988), not the paper's per-element forced-convection resistances
           ``ra ~ 7.4 * sqrt(d / U)`` for the can and the ball (their Eqs. 10/11).

        Departure 2 is **not** absorbed, and that is worth knowing before trusting the
        wind-speed dependence of this correction. The paper's ``fr/ra`` is nearly flat in
        wind speed, because the U-dependence of ``fr`` and of ``ra`` largely cancel; the
        bulk ``ustar**2/u`` is not. Measured on the bundled CH-LAE record (n=27331,
        U 0.2-11.9 m/s), the ratio of the two forms varies by a factor of ~30 across
        USTAR classes -- which the per-class scaling factor does absorb, since it fits one
        constant per class -- but still spreads by a factor of ~4.8 (p10 to p90) *within*
        each of the 20 USTAR classes, and a per-class constant cannot absorb that.

        This is not simply an error: Burba et al. (2006) Sect. 5.2 explicitly sanctions
        solving their Eq. 9 for the ``fr/ra`` ratio empirically against a closed-path
        reference "in place of the Eqs. 9-16", which is what this implementation does. But
        Sect. 5.2 asks for that ratio "for different wind speeds and directions", i.e. as a
        function, and USTAR classes are only a partial proxy for wind speed -- hence the
        residual spread above. Their Eqs. 10-16 also assume a near-vertical instrument with
        laminar boundary layers and no flow obstruction, which Sect. 5.1 cautions about, so
        the paper's own form is not automatically the better choice for a given site.

        Recorded as finding L76; deciding it needs the reference-instrument comparison, not
        a code change.

        Args:
            ts: series, instrument surface temperature (°C)
        """
        # Convert temperatures to Kelvin for the denominator
        ta_k = self.ta + 273.15

        # Term A: Surface - Air temp delta * CO2 density
        # gas_density in [µmol m-3] -> term_a in [K * µmol m-3]
        term_a = (ts - self.ta) * self.gas_density

        # Term B: Aerodynamic resistance * Temp
        term_b = self.ra * ta_k

        # Term C: Water vapor correction factor
        term_c = 1 + 1.6077 * (self.rho_v / self.rho_d)

        return (term_a / term_b) * term_c

    def _estimate_surface_temp_bur06(self) -> pd.Series:
        """
        Estimates the surface temperature based on the provided air temperature
        values using the BUR06 model. The BUR06 model applies a quadratic
        relationship to approximate the surface temperature from air temperature.

        Returns:
            pd.Series: Estimated surface temperature values calculated using the
            BUR06 model.
        """
        ts = 0.0025 * self.ta ** 2 + 0.9 * self.ta + 2.07
        return ts

    def _estimate_surface_temp_jar09(self) -> pd.Series:
        """
        Estimates surface temperature using the JAR09 method.

        This method calculates surface temperature based on ambient temperature and
        a binary series representing daytime or nighttime conditions. It applies
        different linear relationships for daytime and nighttime data.

        Returns:
            pd.Series: A Pandas Series representing the estimated surface temperatures.
        """
        ts = pd.Series(index=self.ta.index, dtype=float)

        # Daytime relation
        ts.loc[self.daytime == 1] = 0.93 * self.ta.loc[self.daytime == 1] + 3.17
        # Nighttime relation
        ts.loc[self.daytime == 0] = 1.05 * self.ta.loc[self.daytime == 0] + 1.52

        return ts

    def plot_diel_cycles(self, showplot: bool = True) -> plt.Figure:
        """
        Plots the mean diurnal cycles.
        Auto-detects if BUR08 surfaces exist and plots them individually.

        Args:
            showplot: if True, call plt.show() to display the figure interactively.
                Set to False in non-interactive environments (Sphinx Gallery, headless
                testing) or when the caller wants to close the figure itself.

        Returns:
            matplotlib Figure.
        """
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec
        import matplotlib.ticker as ticker
        import numpy as np

        info("Plotting Physics Diel Cycles...")

        # Check if BUR08 surfaces exist
        has_bur08 = (self.ts_bottom is not None)

        # Create plot dataframe
        frame = {
            'SWIN': self.swin_pot, 'Ta': self.ta, 'U': self.u, 'Ra': self.ra,
            'FCT_unsc': self.fct_unsc_gf if not self.fct_unsc_gf.empty else self.fct_unsc
        }

        if has_bur08:
            frame.update({
                'Ts_Top': self.ts_top,
                'Ts_Bottom': self.ts_bottom,
                'Ts_Spar': self.ts_spar
            })
            # For heating, we use the weighted average or main window delta
            frame['Delta_T'] = self.ts_bottom - self.ta
        else:
            frame['Ts'] = self.ts
            if 'Ts' in frame and 'Ta' in frame:
                frame['Delta_T'] = self.ts - self.ta
            else:
                frame['Delta_T'] = np.nan

        plot_df = pd.DataFrame(frame)
        if not isinstance(plot_df.index, pd.DatetimeIndex):
            plot_df.index = pd.to_datetime(plot_df.index)

        # --- CONFIGURATION ---
        plot_vars = [
            {'col': 'SWIN', 'title': '1. Incoming Radiation', 'unit': r'$W\ m^{-2}$'},
            {'col': 'Ta', 'title': '2. Air Temperature', 'unit': r'$^{\circ}C$'},
            # Panel 3 is special (Multi-line for BUR08)
            {'col': 'Ts_Multi' if has_bur08 else 'Ts',
             'title': '3. Instrument Surfaces (BUR08)' if has_bur08 else '3. Surface Temp',
             'unit': r'$^{\circ}C$'},
            {'col': 'Delta_T', 'title': r'4. Heating (Main Surf - Ta)', 'unit': r'$\Delta^{\circ}C$'},
            {'col': 'U', 'title': '5. Wind Speed', 'unit': r'$m\ s^{-1}$'},
            {'col': 'Ra', 'title': '6. Aerodynamic Res.', 'unit': r'$s\ m^{-1}$'},
            {'col': 'FCT_unsc', 'title': '7. Unscaled Correction', 'unit': r'$\mu mol$'},
            {'col': None}
        ]

        # Colors
        colors = ['#f1c40f', '#e67e22', '#d35400', '#c0392b', '#3498db', '#9b59b6', '#2c3e50']

        # Settings
        rc_settings = {'font.family': 'sans-serif', 'font.size': 11}

        with style_context(rc_settings):
            fig = plt.figure(figsize=(22, 12), constrained_layout=True)
            gs = gridspec.GridSpec(2, 4, figure=fig)
            axes = [fig.add_subplot(gs[i // 4, i % 4]) for i in range(8)]

            for i, var in enumerate(plot_vars):
                ax = axes[i]
                col_name = var.get('col')
                if col_name is None:
                    ax.axis('off')
                    continue

                # --- SPECIAL HANDLING FOR BUR08 SURFACES (PANEL 3) ---
                if col_name == 'Ts_Multi':
                    # Plot annual means of all 3 surfaces + Ta

                    # 1. Ta (Reference)
                    mean_ta = plot_df['Ta'].groupby(plot_df.index.hour).mean()
                    ax.plot(mean_ta.index, mean_ta.to_numpy(), color='black', ls=':', lw=1.5, label='Ta (Air)')

                    # 2. Surfaces
                    surfs = [('Ts_Bottom', '#c0392b'), ('Ts_Top', '#e67e22'), ('Ts_Spar', '#8e44ad')]
                    for s_col, s_color in surfs:
                        mean_s = plot_df[s_col].groupby(plot_df.index.hour).mean()
                        ax.plot(mean_s.index, mean_s.to_numpy(), color=s_color, lw=2, label=s_col.split('_')[1])

                    ax.legend(fontsize=9, frameon=False, loc='best')
                    ax.set_title(var['title'], fontweight='bold', loc='left')
                    ax.set_ylabel(var['unit'])
                    ax.set_xlim(0, 23)
                    ax.xaxis.set_major_locator(ticker.MultipleLocator(6))
                    continue

                # --- STANDARD PLOTTING ---
                series = plot_df[col_name].dropna()
                if series.empty: continue

                diel = series.groupby([series.index.month, series.index.hour]).mean().unstack()
                annual = series.groupby(series.index.hour).mean()

                ax.plot(annual.index, annual.to_numpy(), color='gray', ls='--', lw=2, alpha=0.5, zorder=1)

                # Monthly lines
                cmap = plt.get_cmap('Spectral_r', 12)
                for m in diel.index:
                    ax.plot(diel.columns, diel.loc[m], color=cmap((m - 0.5) / 12), alpha=0.8)

                ax.set_title(var['title'], fontweight='bold', loc='left')
                ax.set_ylabel(var['unit'], color='#7f8c8d')
                ax.set_xlim(0, 23)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(6))

                if series.min() < 0 < series.max(): ax.axhline(0, lw=1, color='k')

            fig.suptitle("Physics Drivers (CO2)", fontsize=16, fontweight='bold', y=1.02)
            if showplot:
                plt.show()

        return fig


class ScopOptimizer:
    """
    Optimizes scaling factors for self-heating corrections using statistical minimization.

    This class determines the scaling factor (SF or ξ) required to align corrected
    open-path (OP) flux measurements with reference enclosed-path (CP) data.
    It accounts for environmental variability by binning data into classes (e.g.,
    friction velocity or humidity) and optimizing separately for daytime and
    nighttime conditions.

    Core Functionality:
    * **Circular Block Bootstrapping**: Preserves temporal auto-correlation in
      eddy covariance data by resampling contiguous blocks of time-series indices
      during optimization.
    * **L1-Norm Optimization**: Uses a vectorized cost function to minimize the
      absolute difference between the cumulative sums of corrected OP fluxes
      and reference CP fluxes.
    * **Binning Strategy**: Uses quantiles (`qcut`) to ensure statistical
      representativeness across different environmental regimes.

    Key Outputs:
    * **scaling_factors_df**: A summary table containing median scaling factors,
      confidence intervals (1st, 25th, 75th, and 99th percentiles), and error
      metrics for each class bin.

    See Also:
        ScopPhysics : Calculate unscaled flux correction term.
        ScopApplicator : Apply final flux correction using optimization results.

    Example:
        See `examples/flux/lowres/flux_selfheating.py` for complete self-heating
        correction workflow using ScopPhysics, ScopOptimizer, and ScopApplicator classes.
    """

    # A class with fewer complete records than this is not fitted; its records
    # fall back to a neighbouring class's scaling factor (reported by `run()`
    # and listed in `skipped_classes`).
    MIN_ROWS_PER_CLASS = 10

    def __init__(self,
                 class_var: pd.Series,
                 n_classes: int,
                 fct_unsc: pd.Series,
                 daytime: pd.Series,
                 n_bootstrap_runs: int,
                 flux_openpath: pd.Series,
                 flux_closedpath: pd.Series):
        self.n_classes = n_classes
        self.n_bootstrap = n_bootstrap_runs
        self.cols = ColumnConfig()

        # Units match without conversion: fct_unsc and the CO2 fluxes are both
        # in [µmol m-2 s-1].

        # Combine inputs into a single DataFrame for easier grouping
        self.df = pd.DataFrame({
            'class_var': class_var,
            'target': flux_openpath,
            'reference': flux_closedpath,
            'fct_unsc': fct_unsc,
            self.cols.daytime: daytime
        })

        self.scaling_factors_df = pd.DataFrame()
        self.skipped_classes = []

    def run(self) -> pd.DataFrame:
        """
        Executes the optimization routine.
        Uses list accumulation for speed instead of DataFrame.loc assignment.
        """
        results = []
        skipped = []

        # Group by daytime
        for daytime, day_group in self.df.groupby(self.cols.daytime):

            # Create bins (quantiles)
            # 'duplicates=drop' handles cases where data is constant/sparse
            try:
                day_group['bin'] = pd.qcut(day_group['class_var'], self.n_classes, labels=False, duplicates='drop')
            except ValueError:
                # Fallback to linear cut if qcut fails
                day_group['bin'] = pd.cut(day_group['class_var'], self.n_classes, labels=False)

            # 3. Iterate through Bins
            for bin_id, bin_group in day_group.groupby('bin'):
                if bin_group.empty:
                    continue

                # Drop NaNs upfront for this bin
                # (We only need rows where all vars are present)
                valid_bin = bin_group.dropna()
                if len(valid_bin) < self.MIN_ROWS_PER_CLASS:
                    # Say so: a skipped class gets no scaling factor of its own, and
                    # _assign_scaling_factors then resolves its records to a
                    # neighbouring regime's factor via merge_asof(direction=
                    # 'backward'). Silently, that reads as a class that was fitted.
                    skipped.append((daytime, bin_id, len(valid_bin), len(bin_group)))
                    continue

                # Prepare numpy arrays (for speed)
                arr_target = valid_bin['target'].values
                arr_ref = valid_bin['reference'].values
                arr_fct = valid_bin['fct_unsc'].values
                n_samples = len(valid_bin)

                # If n_bootstrap == 0, run once on raw data
                runs = self.n_bootstrap if self.n_bootstrap > 0 else 1
                factors = []
                sos_vals = []

                for _ in range(runs):
                    # Sampling
                    if self.n_bootstrap > 0:
                        # Circular block bootstrap (preserves time correlation)
                        # Block size 12 approx 6 hours (if 30min data)
                        indices = self._block_bootstrap_indices(n_samples, block_size=12)
                        s_target, s_ref, s_fct = arr_target[indices], arr_ref[indices], arr_fct[indices]
                    else:
                        # No bootstrapping
                        s_target, s_ref, s_fct = arr_target, arr_ref, arr_fct

                    # Optimization (SciPy)
                    res = minimize_scalar(
                        self._cost_function_numpy,
                        args=(s_fct, s_target, s_ref),
                        method='bounded', bounds=(0, 50.0))

                    factors.append(res.x)
                    sos_vals.append(res.fun)

                results.append({
                    'DAYTIME': daytime,
                    'GROUP_CLASSVAR': bin_id,
                    'GROUP_CLASSVAR_MIN': valid_bin['class_var'].min(),
                    'GROUP_CLASSVAR_MAX': valid_bin['class_var'].max(),
                    'BOOTSTRAP_RUNS': self.n_bootstrap,
                    'SF_MEDIAN': np.median(factors),
                    'SF_Q25': np.percentile(factors, 25),
                    'SF_Q75': np.percentile(factors, 75),
                    'SF_Q01': np.percentile(factors, 1),
                    'SF_Q99': np.percentile(factors, 99),
                    'SOS_MEDIAN': np.median(sos_vals),
                    'NUMVALS_AVG': n_samples
                })

                detail(f"Finished group {bin_id} (Daytime {daytime}): Median SF = {np.median(factors):.3f}")

        if skipped:
            warn(f"{len(skipped)} of {len(skipped) + len(results)} classes had fewer than "
                 f"{self.MIN_ROWS_PER_CLASS} complete records and got no scaling factor of "
                 f"their own; their records take a neighbouring class's factor:")
            for daytime, bin_id, n_valid, n_total in skipped:
                warn(f"  daytime={daytime} class={bin_id}: {n_valid} complete of {n_total} records")
        self.skipped_classes = skipped

        # Create dataframe
        self.scaling_factors_df = pd.DataFrame(results)
        return self.scaling_factors_df

    @staticmethod
    def _cost_function_numpy(factor, fct_arr, target_arr, ref_arr):
        """
        Vectorized Cost Function using NumPy.
        Objective: Minimize L1 norm of the difference between cumulative sums.
        """
        corrected = target_arr + (fct_arr * factor)
        # diff = Cumulative(Corrected) - Cumulative(Reference)
        diff = np.cumsum(corrected) - np.cumsum(ref_arr)
        return np.sum(np.abs(diff))

    @staticmethod
    def _block_bootstrap_indices(n: int, block_size: int) -> np.ndarray:
        """
        Generates indices for circular block bootstrapping using vectorized NumPy operations.

        Args:
            n: Total number of data points.
            block_size: Length of each contiguous block.

        Returns:
            np.ndarray: An array of resampled indices of length n.
        """
        # Calculate how many blocks are needed to cover the array
        num_blocks = int(np.ceil(n / block_size))

        # Randomly select start positions for each block
        start_indices = np.random.randint(0, n, size=num_blocks)

        # Create a 2D array of indices using broadcasting
        # Shape (num_blocks, 1) + Shape (1, block_size) -> Shape (num_blocks, block_size)
        # logic: start_index + [0, 1, 2, ... block_size-1]
        offsets = np.arange(block_size)
        indices_2d = start_indices[:, None] + offsets[None, :]

        # Flatten the 2D array into a 1D array
        indices_flat = indices_2d.flatten()

        # Handle circularity and trim
        # Modulo n (%) ensures that if a block goes past the end, it wraps to the start
        indices_circular = indices_flat % n

        # Trim to the exact original length n (since num_blocks * block_size >= n)
        return indices_circular[:n]

    def plot(self, showplot: bool = True) -> Optional[plt.Figure]:
        """Plots optimized scaling factors with confidence intervals.

        Args:
            showplot: if True, call plt.show() to display the figure interactively.
                Set to False in non-interactive environments (Sphinx Gallery, headless
                testing) or when the caller wants to close the figure itself.

        Returns:
            matplotlib Figure, or None if there are no fitted scaling factors to plot.
        """
        if self.scaling_factors_df.empty:
            return None

        info("Plotting Scaling Factors...")
        plot_df = self.scaling_factors_df.copy()

        styles = {
            1: {'color': '#d35400', 'label': 'Daytime', 'marker': 'o'},
            0: {'color': '#2980b9', 'label': 'Nighttime', 'marker': 's'}
        }

        fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)

        for day_flag, group in plot_df.groupby('DAYTIME'):
            group = group.sort_values('GROUP_CLASSVAR_MIN')
            style = styles.get(day_flag, {'color': 'k', 'label': '?', 'marker': 'x'})

            x = group['GROUP_CLASSVAR_MIN']

            # Confidence Intervals
            ax.fill_between(x, group['SF_Q01'], group['SF_Q99'], color=style['color'], alpha=0.1, edgecolor='none')
            ax.fill_between(x, group['SF_Q25'], group['SF_Q75'], color=style['color'], alpha=0.25, edgecolor='none')

            # Median
            ax.plot(x, group['SF_MEDIAN'], color=style['color'], marker=style['marker'],
                    lw=2, label=f"{style['label']} (N={group['NUMVALS_AVG'].mean():.0f})")

        ax.set_title("Scaling Factors vs Class Variable", fontsize=14, fontweight='bold', loc='left', color='#333333')
        ax.set_ylabel(r"Scaling Factor ($\xi$)", fontsize=11)
        ax.set_xlabel("Class Variable", fontsize=11)
        ax.axhline(0, lw=1, color='k', linestyle='-', zorder=0)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(frameon=False)

        # Despine
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if showplot:
            plt.show()

        return fig

    def stats(self):
        """
        Prints a professional summary of the optimization results,
        including global averages and per-bin details.
        """
        if self.scaling_factors_df.empty:
            _console.print("(!) No optimization results found. Run .run() first.")
            return

        df = self.scaling_factors_df

        # Helper for separators
        def print_sep(char='-', length=75):
            _console.print(char * length)

        vspace("\n")
        print_sep('=', 75)
        _console.print(f"{'SCALING FACTOR OPTIMIZATION REPORT':^75}")
        print_sep('=', 75)

        _console.print("Flux Type      : CO2")
        _console.print(f"Bootstrap Runs : {self.n_bootstrap}")
        _console.print(f"Total Bins     : {len(df)}")
        print_sep('-', 75)

        # --- 1. GLOBAL SUMMARY (Day vs Night) ---
        _console.print(f"{'1. GLOBAL SUMMARY (Median of Bins)':<40}")
        print_sep('.', 75)
        _console.print(f"{'Period':<15} | {'Median SF':>10} | {'Mean Uncertainty (IQR)':>22} | {'N_Avg':>8}")

        summary_groups = df.groupby('DAYTIME')
        for daytime, group in summary_groups:
            period = "Daytime" if daytime == 1 else "Nighttime"
            median_sf = group['SF_MEDIAN'].median()
            mean_iqr = (group['SF_Q75'] - group['SF_Q25']).mean()
            mean_n = group['NUMVALS_AVG'].mean()

            _console.print(f"{period:<15} | {median_sf:>10.3f} | {mean_iqr:>22.3f} | {mean_n:>8.0f}")

        vspace("\n")

        # --- 2. DETAILED BIN REPORT ---
        _console.print(f"{'2. DETAILED BIN BREAKDOWN':<40}")
        print_sep('.', 75)

        # Header
        # Range column needs space for "123.45 - 123.45"
        header = (f"{'Bin':<4} | {'Class Range':^19} | {'N':>5} | "
                  f"{'Median SF':>16} | {'99% CI':^16} | {'Error (SOS)':>10}")
        _console.print(header)
        print_sep('-', 75)

        # Iterate Day then Night
        for daytime in [1, 0]:
            subset = df[df['DAYTIME'] == daytime].sort_values('GROUP_CLASSVAR_MIN')
            if subset.empty:
                continue

            period_label = "DAYTIME" if daytime == 1 else "NIGHTTIME"
            _console.print(f"--- {period_label} ---")

            for idx in subset.index:
                # Format the range string
                r_min, r_max = subset.loc[idx, 'GROUP_CLASSVAR_MIN'], subset.loc[idx, 'GROUP_CLASSVAR_MAX']
                range_str = f"{r_min:>7.2f} - {r_max:<7.2f}"

                # Format CI string
                ci_str = f"[{subset.loc[idx, 'SF_Q01']:>4.2f}-{subset.loc[idx, 'SF_Q99']:<4.2f}]"

                _console.print(f"{int(subset.loc[idx, 'GROUP_CLASSVAR']):<4} | "
                                f"{range_str:^19} | "
                                f"{int(subset.loc[idx, 'NUMVALS_AVG']):>5} | "
                                f"{subset.loc[idx, 'SF_MEDIAN']:>16.3f} | "
                                f"{ci_str:^16} | "
                                f"{subset.loc[idx, 'SOS_MEDIAN']:>10.2f}")
            vspace()  # Spacer between day/night

        print_sep('=', 75)
        vspace("\n")

    def get(self) -> pd.DataFrame:
        """Return the fitted scaling-factors DataFrame."""
        return self.scaling_factors_df


class ScopApplicator:
    """
    Applies optimized scaling factors to raw open-path flux data.

    This class serves as the final stage of the SCOP workflow, merging the physical
    modeling from `ScopPhysics` with the statistical weights derived in
    `ScopOptimizer` to produce the final corrected flux product.

    Core Functionality:
    * **Scaling Factor Assignment**: Maps optimized scaling factors to the
      time-series based on the environmental class variable (e.g., USTAR)
      using a backward-searching `merge_asof`.
    * **MDV Imputation**: Provides a fallback mechanism using Mean Diurnal
      Variation (Month-Hour-Minute medians) to assign scaling factors when
      primary environmental drivers are missing.
    * **Flux Correction**: Calculates the final Flux Correction Term (FCT) and
      adds it to the raw open-path flux: Flux_corr = Flux_raw + (FCT_unsc * SF).
    * **Diagnostics**: Generates a comprehensive dashboard comparing uncorrected,
      corrected, and reference fluxes across time-series, cumulative budgets,
      and diel cycles.

    Key Outputs:
    * **Final Corrected Flux**: The corrected NEE (CO2) series.
    * **FCT**: The final applied correction term in physical units.

    Column names:
        The names of the `fct_unsc` and `daytime` input series are not part of the
        contract — both are renamed to the class's own column names (`ColumnConfig`)
        on input, so a correction term straight from `ScopPhysics` is accepted whether
        or not it was gap-filled. The correction term is renamed to the neutral
        `ColumnConfig.fct_unsc` ('FCT_UNSC') rather than to `.fct_unsc_gf`
        ('FCT_UNSC_gfXG'): this class does not gap-fill anything, so a `_gf` name in its
        results dataframe would claim a fill that may never have happened. The
        `flux_openpath` and `classvar` names *are* kept and appear in the results
        dataframe.

    See Also:
        ScopPhysics : Calculate unscaled flux correction term.
        ScopOptimizer : Determine scaling factors from parallel IRGA measurements.

    Example:
        See `examples/flux/lowres/flux_selfheating.py` for complete self-heating
        correction workflow using ScopPhysics, ScopOptimizer, and ScopApplicator classes.
    """

    def __init__(self,
                 fct_unsc: pd.Series,
                 scaling_factors_df: pd.DataFrame,
                 flux_openpath: pd.Series,
                 classvar: pd.Series,
                 daytime: pd.Series):
        """
        Args:
            fct_unsc: series, unscaled flux correction term (flux units), as produced by
                `ScopPhysics` — either `.fct_unsc` (ungapfilled) or `.fct_unsc_gf`.
                Its name is ignored; it is renamed to `ColumnConfig.fct_unsc` internally
                and appears under that name in the results dataframe, whichever of the two
                was passed.
            scaling_factors_df: dataframe of fitted scaling factors from `ScopOptimizer.get()`,
                carrying the columns 'DAYTIME', 'GROUP_CLASSVAR', 'GROUP_CLASSVAR_MIN' and
                'SF_MEDIAN'.
            flux_openpath: series, uncorrected open-path flux (µmol m-2 s-1). Its name is
                kept and appears in the results dataframe.
            classvar: series, environmental class variable the scaling factors were binned
                by (e.g. USTAR). Its name is kept and appears in the results dataframe and
                in the reports.
            daytime: series, day/night flag (daytime=1, nighttime=0). Its name is ignored;
                it is renamed to `ColumnConfig.daytime` internally.
        """
        self.cols = ColumnConfig()

        # The applicator works in its own column names throughout: run(), stats() and the
        # dashboard all read self.cols.fct_unsc and self.cols.daytime. Renaming the two
        # inputs here is what makes any legally named series acceptable — ScopPhysics
        # produces 'FCT_UNSC' without gap-filling and 'FCT_UNSC_gfXG' with it, and a
        # day/night flag may carry any name; all three used to raise KeyError, one in run()
        # and one in the merge_asof of _assign_scaling_factors().
        # The target of that rename is the neutral fct_unsc, not fct_unsc_gf: this class
        # accepts either input and gap-fills neither, so naming its own column '..._gfXG'
        # credited a fill that may never have run.
        self.fct_unsc = fct_unsc.copy().rename(self.cols.fct_unsc)
        self.scaling_factors_df = scaling_factors_df.copy()
        self.flux_openpath = flux_openpath.copy()
        self.classvar = classvar.copy()
        self.daytime = daytime.copy().rename(self.cols.daytime)

        self.col_flux_corr = f"NEE{self.cols.flux_corr_suffix}"
        # Informational flag (not consumed by FlagQCF): 1 = correction applied,
        # 0 = measured flux carried through uncorrected, NaN = no measured flux.
        self.col_flux_corr_flag = f"FLAG_{self.col_flux_corr}_ISCORRECTED"

        frame = {self.fct_unsc.name: self.fct_unsc, self.flux_openpath.name: self.flux_openpath,
                 self.classvar.name: self.classvar, self.daytime.name: self.daytime}
        self.df = pd.DataFrame(frame, index=self.flux_openpath.index)

    def get_results(self) -> pd.DataFrame:
        """Return the corrected results DataFrame."""
        return self.df

    def run(self):

        # Assign scaling factors depending on the class var (e.g. USTAR)
        """Apply the self-heating correction to the data."""
        self.df = self._assign_scaling_factors()

        # Calculate final flux correction term
        # Corrected OP = uncorrected OP + (FCT_unscaled * ScalingFactor)
        self.df[self.cols.fct] = self.df[self.cols.fct_unsc] * self.df[self.cols.sf]

        # Apply correction. A record with a measured flux but no correction term is
        # carried through *uncorrected* rather than deleted: `flux + NaN` used to
        # propagate, so a missing correction silently removed a real measurement
        # from the deliverable. The flag says which is which, so nobody has to
        # guess whether a value was corrected.
        applied = self.df[self.cols.fct].notna()
        self.df[self.col_flux_corr] = self.df[self.flux_openpath.name] + self.df[self.cols.fct].fillna(0)
        self.df[self.col_flux_corr_flag] = applied.astype(int).where(
            self.df[self.flux_openpath.name].notna())

        n_carried = int((self.df[self.flux_openpath.name].notna() & ~applied).sum())
        if n_carried:
            warn(f"{n_carried} records have a measured flux but no correction term; they are "
                 f"carried through uncorrected and flagged 0 in '{self.col_flux_corr_flag}'.")
        # self.df[self.cols.fct] = self.df[self.cols.fct_unsc_gf] * self.df[self.cols.sf]
        # self.df[self.cols.flux_corr_suffix] = self.df[self.flux_openpath.name] + self.df[self.cols.fct]

    def _assign_scaling_factors(self) -> pd.DataFrame:

        # --- 1. STANDARD LOOKUP (Primary Method) ---
        # Uses actual class variable (e.g. USTAR) to look up the Scaling Factor

        valid_mask = self.classvar.notna() & self.daytime.notna()

        if valid_mask.sum() > 0:
            df_valid = self.df.loc[valid_mask].copy()

            # Sort copy by USTAR for the merge_asof
            df_valid = df_valid.sort_values(by=self.classvar.name)

            sf_sorted = self.scaling_factors_df.sort_values(by='GROUP_CLASSVAR_MIN')

            # Merge based on USTAR bins (Backward search)
            merged_subset = pd.merge_asof(
                df_valid,
                sf_sorted[['DAYTIME', 'GROUP_CLASSVAR_MIN', 'GROUP_CLASSVAR', 'SF_MEDIAN']],
                left_on=self.classvar.name,
                right_on='GROUP_CLASSVAR_MIN',
                by=self.daytime.name,
                direction='backward'
            )

            # Handle Low Outliers (< lowest bin)
            if merged_subset['SF_MEDIAN'].isna().any():
                merged_subset['SF_MEDIAN'] = merged_subset.groupby(self.daytime.name)['SF_MEDIAN'].transform(
                    lambda x: x.bfill())
                merged_subset['GROUP_CLASSVAR'] = merged_subset.groupby(self.daytime.name)['GROUP_CLASSVAR'].transform(
                    lambda x: x.bfill())

            # Assign found SFs back to main DataFrame
            # Note: self.df is NOT sorted here, we use the index to map values back
            self.df.loc[df_valid.index, self.cols.class_var_group] = merged_subset['GROUP_CLASSVAR'].values
            self.df.loc[df_valid.index, self.cols.sf] = merged_subset['SF_MEDIAN'].values

        # --- 2. GAP FILLING: MEDIAN DIURNAL VARIATION (MDV) ---

        missing_sf_mask = self.df[self.cols.sf].isna()
        # missing_sf_mask = self.df[self.flux_openpath.name].notna() & self.df[self.cols.sf].isna()

        if missing_sf_mask.any():
            n_missing = missing_sf_mask.sum()
            warn(f"(!) Warning: {n_missing} fluxes missing Scaling Factor (due to missing {self.classvar.name}).")
            info("    Imputing using Month-Daytime-Hour-Minute Diel Cycle Median...")

            # --- KEY CHANGE: USE ORIGINAL FLUX INDEX ---
            # We access the index directly from the original input series stored in self.
            # This ensures strict alignment with the input data structure.
            idx = self.flux_openpath.index

            if not isinstance(idx, pd.DatetimeIndex):
                # Fallback if input series wasn't a time series (unlikely in this context)
                idx = pd.to_datetime(idx)

            # A. PREPARE KEYS USING ORIGINAL INDEX
            # We ensure self.df aligns with this index before assigning columns
            # (In standard usage, self.df already shares this index, but this is explicit safety)
            self.df['__MONTH'] = idx.month
            self.df['__HOUR'] = idx.hour
            self.df['__MINUTE'] = idx.minute

            # B. DEFINE GROUPER
            grouper = [
                self.df['__MONTH'],
                self.df[self.daytime.name],
                self.df['__HOUR'],
                self.df['__MINUTE']
            ]

            # C. CREATE LOOKUP TABLE
            sf_lut_series = self.df.groupby(grouper)[self.cols.sf].median()

            sf_lut_df = sf_lut_series.reset_index()
            sf_lut_df.columns = ['__MONTH', self.daytime.name, '__HOUR', '__MINUTE', 'SF_MEDIAN_LUT']

            # D. MERGE LUT BACK
            # We use reset_index() to preserve the time index during the merge
            df_temp = self.df.reset_index()

            # Merge on the calculated time columns
            df_merged = df_temp.merge(
                sf_lut_df,
                on=['__MONTH', self.daytime.name, '__HOUR', '__MINUTE'],
                how='left'
            )

            # Restore the index from the temp dataframe
            df_merged.set_index(df_temp.columns[0], inplace=True)
            self.df['SF_MEDIAN_LUT'] = df_merged['SF_MEDIAN_LUT']

            # E. FILL GAPS
            self.df.loc[missing_sf_mask, self.cols.sf] = self.df.loc[missing_sf_mask, self.cols.sf].fillna(
                self.df.loc[missing_sf_mask, 'SF_MEDIAN_LUT']
            )

            # F. FALLBACK (Edge Cases)
            # Check what is still missing after applying the fine-grained LUT
            remaining_missing = self.df[self.flux_openpath.name].notna() & self.df[self.cols.sf].isna()

            if remaining_missing.any():
                info(
                    f"    (!) {remaining_missing.sum()} items still NaN (Exact Month-Hour-Minute combo never observed).")

                # --- DIAGNOSTIC: PRINT MISSING COMBINATIONS ---
                detail("    [DEBUG] The following (Month, Daytime, Hour, Minute) combinations are missing from the LUT:")

                # Select the relevant columns for the missing rows
                missing_combos = self.df.loc[remaining_missing, ['__MONTH', self.daytime.name, '__HOUR', '__MINUTE']]

                # Count how many times each specific missing combination occurs
                # This returns a readable Series indexed by the combinations
                missing_counts = missing_combos.value_counts().sort_index()

                # Print the list (Month, Daytime, Hour, Minute) -> Count of missing records
                _console.print(missing_counts)
                detail("    -----------------------------------------------------------------------------------------")
                # ----------------------------------------------

                info("    -> Filling edge cases with global Month-Daytime median.")

                # Coarser fallback: Just Month + Daytime (ignoring exact hour/minute)
                coarse_grouper = [self.df['__MONTH'], self.df[self.daytime.name]]
                sf_coarse = self.df.groupby(coarse_grouper)[self.cols.sf].transform('median')
                self.df.loc[remaining_missing, self.cols.sf] = self.df.loc[remaining_missing, self.cols.sf].fillna(
                    sf_coarse)

            # G. CLEANUP
            cols_to_drop = ['__MONTH', '__HOUR', '__MINUTE', 'SF_MEDIAN_LUT']
            self.df.drop(columns=[c for c in cols_to_drop if c in self.df.columns], inplace=True)

            n_filled = n_missing - (self.df[self.flux_openpath.name].notna() & self.df[self.cols.sf].isna()).sum()
            info(f"    > Successfully imputed {n_filled} missing Scaling Factors.")

        return self.df.sort_index()

    def _gapfilling_lut(self, series):
        """Gap-fill time series using look-up table (LUT)

        """
        # 1. Calculate the mean for every (Month, Hour) group
        # 'transform' calculates the mean and broadcasts it back to the original index size
        lutvals = series.groupby([series.index.month, series.index.hour]).transform('mean')

        # 2. Fill the gaps in the original series using these means
        series_gf = series.fillna(lutvals)

        return series_gf, lutvals

    def stats(self, flux_closedpath: Optional[pd.Series] = None):
        """
        Prints a detailed report including:
        1. Assignment Method (Direct Lookup vs. MDV Imputation).
        2. Correction Magnitude (Shift in fluxes).
        3. Accuracy Metrics (if Reference is provided).
        """
        import numpy as np

        # --- 1. SAFETY CHECKS ---
        if self.col_flux_corr not in self.df.columns:
            _console.print("(!) No corrected data found. Run .run() first.")
            return

        # Prepare Reference if available
        cp_col = None
        if flux_closedpath is not None:
            cp_col = flux_closedpath.name if flux_closedpath.name else 'flux_closedpath'
            self.df[cp_col] = flux_closedpath

        # Define Columns
        col_op = self.flux_openpath.name
        col_corr = self.col_flux_corr
        col_sf = self.cols.sf
        col_key = self.classvar.name

        # --- 2. ASSIGNMENT STATISTICS ---
        # Logic:
        # - Direct: Flux exists AND ClassVar (USTAR) exists.
        # - Imputed: Flux exists BUT ClassVar is missing (so we used MDV).

        # Filter to rows where we actually have Open-Path data
        op_mask = self.df[col_op].notna()
        df_active = self.df.loc[op_mask]

        n_total = len(df_active)
        n_direct = df_active[col_key].notna().sum()
        n_imputed = n_total - n_direct

        pct_direct = (n_direct / n_total) * 100
        pct_imputed = (n_imputed / n_total) * 100

        # --- 3. SCALING FACTOR STATISTICS ---
        mean_sf_day = df_active.loc[df_active[self.cols.daytime] == 1, col_sf].median()
        mean_sf_night = df_active.loc[df_active[self.cols.daytime] == 0, col_sf].median()

        # --- 4. FLUX MAGNITUDE STATS ---
        sum_raw = df_active[col_op].sum()
        sum_corr = df_active[col_corr].sum()
        net_change = sum_corr - sum_raw

        # Helper for printing
        def print_sep(char='-', length=75):
            _console.print(char * length)

        # ================= REPORT =================
        vspace("\n")
        print_sep('=', 75)
        _console.print(f"{'FLUX CORRECTION REPORT':^75}")
        print_sep('=', 75)
        _console.print("Flux Type      : CO2")
        _console.print(f"Total Records  : {n_total:,}")
        print_sep('-', 75)

        # SECTION A: ASSIGNMENT DETAILS
        _console.print(f"{'1. SCALING FACTOR ASSIGNMENT':<40} {'(Method Used)':>34}")
        print_sep('.', 75)

        _console.print(f"   Direct Lookup (Valid {col_key}) : {n_direct:>8,}  ({pct_direct:>5.1f}%)")

        # Highlight Imputation
        imp_symbol = "!" if pct_imputed > 10 else "i"
        _console.print(f" {imp_symbol} Gap-Filled    (MDV Imputation) : {n_imputed:>8,}  ({pct_imputed:>5.1f}%)")

        _console.print(f"\n   Median Scaling Factor (Day)     : {mean_sf_day:.3f}")
        _console.print(f"   Median Scaling Factor (Night)   : {mean_sf_night:.3f}")
        vspace("\n")

        # SECTION B: BUDGET IMPACT
        _console.print(f"{'2. CORRECTION IMPACT (Budget)':<40} {'(Units: Sum)':>34}")
        print_sep('.', 75)
        _console.print(f"   Uncorrected Sum                 : {sum_raw:>15,.0f}")
        _console.print(f"   Corrected Sum                   : {sum_corr:>15,.0f}")
        _console.print(f"   Net Adjustment                  : {net_change:>15,.0f}  ({(net_change / abs(sum_raw)) * 100:+.1f}%)")

        # SECTION C: ACCURACY (Only if Ref provided)
        if cp_col:
            sum_ref = df_active[cp_col].sum()
            resid = df_active[col_corr] - df_active[cp_col]
            rmse = np.sqrt((resid ** 2).mean())
            slope, _ = np.polyfit(df_active[cp_col].fillna(0), df_active[col_corr].fillna(0), 1)

            vspace("\n")
            _console.print(f"{'3. ACCURACY vs REFERENCE':<40}")
            print_sep('.', 75)
            _console.print(f"   Reference Sum                   : {sum_ref:>15,.0f}")
            _console.print(f"   Recovery (Corrected / Ref)      : {(sum_corr / sum_ref) * 100:>14.1f}%")
            _console.print(f"   RMSE                            : {rmse:>15.3f}")
            _console.print(f"   Slope (m)                       : {slope:>15.3f}")

        print_sep('=', 75)
        vspace("\n")

    def plot_dashboard(self, flux_closedpath: Optional[pd.Series] = None,
                       showplot: bool = True) -> Optional[plt.Figure]:
        """
        Generates a master dashboard with INCREASED FONT SIZES for better readability.

        Args:
            flux_closedpath: optional series, closed-path reference flux, added as a
                comparison line and used for the residual panels.
            showplot: if True, call plt.show() to display the figure interactively.
                Set to False in non-interactive environments (Sphinx Gallery, headless
                testing) or when the caller wants to close the figure itself. The
                dashboard is 24x20 inches, so a script that draws it in a loop should
                close the returned figure.

        Returns:
            matplotlib Figure, or None if `run()` has not been called yet.
        """

        info("Generating Comprehensive Flux Dashboard (Large Font Edition)...")

        # --- 1. DATA PREPARATION ---
        if self.col_flux_corr not in self.df.columns:
            warn(f"Warning: '{self.col_flux_corr}' not found. Run .run() first.")
            return None

        plot_df = self.df.copy()

        if not isinstance(plot_df.index, pd.DatetimeIndex):
            try:
                plot_df.index = pd.to_datetime(plot_df.index)
            except Exception as e:
                raise TypeError("Index must be DatetimeIndex.") from e

        cp_col_name = None
        if flux_closedpath is not None:
            cp_col_name = flux_closedpath.name if flux_closedpath.name else 'flux_closedpath'
            plot_df[cp_col_name] = flux_closedpath

        OP_COL = self.flux_openpath.name
        CORR_COL = self.col_flux_corr
        DIFF_COL = 'diff_corr_ref'

        if cp_col_name and cp_col_name in plot_df.columns:
            plot_df[DIFF_COL] = plot_df[CORR_COL] - plot_df[cp_col_name]
        else:
            plot_df[DIFF_COL] = np.nan

        # --- 2. GLOBAL STYLE CONFIG ---
        STYLE = {
            OP_COL: {'label': 'Uncorrected (OP)', 'color': '#95a5a6', 'zorder': 1},
            cp_col_name: {'label': 'Reference (CP)', 'color': '#2c3e50', 'zorder': 2},
            CORR_COL: {'label': 'Corrected (OP)', 'color': '#e74c3c', 'zorder': 3},
            DIFF_COL: {'label': 'Residual', 'color': '#8e44ad', 'zorder': 2}
        }

        # --- FONT CONFIGURATION ---
        # We use a context manager to set global defaults larger,
        # then specific elements are tweaked further below.
        rc_settings = {
            'font.family': 'sans-serif',
            'font.size': 14,  # Base font size (was ~10)
            'axes.titlesize': 16,  # Subplot titles
            'axes.labelsize': 14,  # Axis labels
            'xtick.labelsize': 12,  # Ticks
            'ytick.labelsize': 12,
            'legend.fontsize': 13,
            'figure.titlesize': 20
        }

        with style_context(rc_settings):

            # --- 3. LAYOUT SETUP ---
            fig = plt.figure(figsize=(24, 20), constrained_layout=True)
            gs = gridspec.GridSpec(4, 4, figure=fig, height_ratios=[1.2, 0.8, 1, 1])

            ax_ts = fig.add_subplot(gs[0, :])
            ax_day = fig.add_subplot(gs[1, 0])
            ax_night = fig.add_subplot(gs[1, 1])
            ax_all = fig.add_subplot(gs[1, 2:])

            diel_axes = []
            for r in [2, 3]:
                for c in range(4):
                    diel_axes.append(fig.add_subplot(gs[r, c]))

            common_date_fmt = mdates.DateFormatter('%b')

            # =================================================================
            # SECTION A: TIME SERIES (Row 0)
            # =================================================================
            cols_ts = [OP_COL, cp_col_name, CORR_COL]
            for col in cols_ts:
                if col not in plot_df.columns or col is None: continue
                s = STYLE.get(col, {})

                # Scatter
                ax_ts.scatter(plot_df.index, plot_df[col], s=3, color=s['color'],
                              alpha=0.2, edgecolors='none', zorder=s['zorder'])
                # Trend
                rolling = plot_df[col].rolling(window=336, center=True, min_periods=1).mean()
                ax_ts.plot(rolling.index, rolling, color=s['color'], lw=2.5,
                           alpha=0.9, zorder=s['zorder'] + 10, label=s['label'])

            # Larger Title/Label
            ax_ts.set_title("A. Flux Time Series & Trends", fontsize=18, fontweight='bold', loc='left', pad=10)
            ax_ts.set_ylabel(r"$\mu mol\ m^{-2}\ s^{-1}$", fontsize=14, fontweight='medium')
            ax_ts.axhline(0, color='k', lw=1, zorder=5)
            ax_ts.legend(loc='upper left', frameon=False, ncol=3, fontsize=13, markerscale=2)
            ax_ts.set_xlim(plot_df.index.min(), plot_df.index.max())

            # =================================================================
            # SECTION B: BUDGETS (Row 1)
            # =================================================================
            scenarios = [
                {'ax': ax_day, 'title': 'B1. Daytime Budget', 'mask': plot_df[self.cols.daytime] == 1},
                {'ax': ax_night, 'title': 'B2. Nighttime Budget', 'mask': plot_df[self.cols.daytime] == 0},
                {'ax': ax_all, 'title': 'B3. Total Budget', 'mask': slice(None)}
            ]

            for scen in scenarios:
                ax = scen['ax']
                subset = plot_df.loc[scen['mask']].dropna(subset=[c for c in cols_ts if c in plot_df.columns])

                for col in cols_ts:
                    if col not in subset.columns or col is None: continue
                    s = STYLE.get(col, {})
                    cumsum = subset[col].cumsum()

                    ax.plot(subset.index, cumsum, color=s['color'], lw=3, label=s['label'])

                    # Larger Annotation
                    if not cumsum.empty:
                        ax.text(subset.index[-1], cumsum.iloc[-1], f" {cumsum.iloc[-1]:.0f}",
                                color=s['color'], fontsize=11, fontweight='bold', va='center')

                ax.set_title(scen['title'], fontsize=16, fontweight='bold', loc='left')
                ax.xaxis.set_major_formatter(common_date_fmt)
                if scen['ax'] == ax_day: ax.set_ylabel(r"Cumulative $\Sigma$", fontsize=14)
                if scen['ax'] == ax_all: ax.legend(loc='best', frameon=False, fontsize=12)

            # =================================================================
            # SECTION C: DIEL CYCLES (Rows 2 & 3)
            # =================================================================
            diel_vars = [
                {'col': self.cols.fct_unsc, 'title': r'C1. Unscaled Corr. ($FCT_{unsc}$)', 'unit': r'$\mu mol$'},
                {'col': self.cols.sf, 'title': r'C2. Scaling Factor ($\xi$)', 'unit': '-'},
                {'col': self.cols.fct, 'title': 'C3. Final Correction Term', 'unit': r'$\mu mol$'},
                {'col': None},
                {'col': OP_COL, 'title': 'C4. OP Flux (Uncorrected)', 'unit': r'$\mu mol$'},
                {'col': cp_col_name, 'title': 'C5. CP Flux (Reference)', 'unit': r'$\mu mol$'},
                {'col': CORR_COL, 'title': 'C6. OP Flux (Corrected)', 'unit': r'$\mu mol$'},
                {'col': DIFF_COL, 'title': 'C7. Residual (Corrected - Ref)', 'unit': r'$\mu mol$'},
            ]

            cmap = plt.get_cmap('Spectral_r', 12)
            norm = plt.Normalize(vmin=0.5, vmax=12.5)

            for i, var in enumerate(diel_vars):
                ax = diel_axes[i]
                col_name = var.get('col')
                if col_name is None or col_name not in plot_df.columns:
                    ax.axis('off')
                    continue

                series = plot_df[col_name].dropna()
                if series.empty: continue

                diel = series.groupby([series.index.month, series.index.hour]).mean().unstack()
                annual = series.groupby(series.index.hour).mean()

                ax.plot(annual.index, annual.to_numpy(), color='#7f8c8d', ls='--', lw=2, zorder=1, alpha=0.5)
                for month in diel.index:
                    ax.plot(diel.columns, diel.loc[month], color=cmap(norm(month)),
                            lw=2, alpha=0.8, zorder=2)

                # Larger Subplot Titles and labels
                ax.set_title(var['title'], fontsize=14, fontweight='bold', loc='left', pad=8)
                ax.set_ylabel(var['unit'], fontsize=11, color='#555555')
                ax.set_xlim(0, 23)
                ax.xaxis.set_major_locator(ticker.MultipleLocator(6))  # Keeps ticks clean (0, 6, 12, 18)

                if series.min() < 0 < series.max():
                    ax.axhline(0, color='k', lw=1, zorder=0)

            # --- 4. FINISHING TOUCHES ---

            # Apply global spine formatting
            for ax in [ax_ts, ax_day, ax_night, ax_all] + diel_axes:
                if not ax.axison: continue
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_linewidth(0.8)
                ax.spines['bottom'].set_linewidth(0.8)
                ax.grid(True, ls=':', alpha=0.5)

            # Colorbar
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=diel_axes, orientation='vertical',
                                fraction=0.02, pad=0.02, aspect=35)

            cbar.set_label('Month', rotation=270, labelpad=20, fontsize=13)
            cbar.set_ticks(range(1, 13))
            cbar.set_ticklabels(['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'])
            cbar.outline.set_visible(False)

            if showplot:
                plt.show()

        return fig
