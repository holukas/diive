"""
STORAGE TERM CORRECTION
=======================

Add gas storage term to flux measurements (single-point profile approximation).

See examples/flux/postprocessingchain/postprocessingchain_composable.py for a working example
with storage term screening.

Part of the diive library: https://github.com/holukas/diive
"""

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd
from pandas import DataFrame

from diive.core.dfun.stats import sstats  # Time series stats
from diive.core.funcs.funcs import validate_id_string
from diive.core.plotting.heatmap_datetime import HeatmapDateTime
from diive.core.utils.console import detail, info, rule, warn

#: Plausible range of the storage term of each flux, for ``screen_storage_outliers``.
#: The flux chain screens only SC by default (``screens_storage_by_default``).
#: SC (umol m-2 s-1) as RFlux cleanFlux and FluxIT. SLE and SH (W m-2) are diive's own: a
#: 5 K change of the air temperature or a 2 g kg-1 change of the specific humidity in
#: 30 min, below a sensor 30 m high, gives about 100 W m-2.
STORAGE_LIMITS = {'FC': (-100.0, 70.0), 'LE': (-100.0, 100.0), 'H': (-100.0, 100.0)}


#: Storage term of each flux in the EddyPro FLUXNET files.
STORAGE_COLUMNS = {'FC': 'SC_SINGLE', 'FH2O': 'SH2O_SINGLE', 'LE': 'SLE_SINGLE',
                   'ET': 'SET_SINGLE', 'FN2O': 'SN2O_SINGLE', 'FCH4': 'SCH4_SINGLE',
                   'H': 'SH_SINGLE'}


def screens_storage_by_default(fluxcol: str) -> bool:
    """True if the flux chain screens the storage term of ``fluxcol`` for outliers by default.

    Only for the CO2 flux FC, as FluxIT and RFlux cleanFlux. For LE, nearly all values that the
    screen removes are real changes of the humidity (CH-LAE and CH-DAV, checked against a second
    sensor). For H, about two thirds of them are real at CH-DAV (L496).
    """
    return fluxcol == 'FC'


def _hinges(x) -> tuple[float, float]:
    """Lower and upper hinge of the values ``x`` (Tukey, as R ``fivenum`` and ``boxplot.stats``):
    the medians of the lower and upper half, not quantiles."""
    import numpy as np
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    n4 = np.floor((n + 3) / 2.0) / 2.0
    d = np.array([n4, n + 1 - n4])
    h = 0.5 * (x[np.floor(d).astype(int) - 1] + x[np.ceil(d).astype(int) - 1])
    return float(h[0]), float(h[1])


class FluxStorageCorrectionSinglePointEddyPro:
    """Add a storage correction term to eddy covariance flux measurements.

    Applies storage flux correction at Level-3.1 in Swiss FluxNet processing.
    The storage term—the change in gas or heat concentration over time—is added
    to the measured eddy covariance flux.

    Automatically detects the storage variable from flux type, optionally removes
    spikes from the storage term, gap-fills missing and removed values using a
    rolling median, and tracks which values were filled.

    **Output naming:** FC becomes NEE (storage-corrected CO2 flux); other fluxes
    (LE, H, FH2O, etc.) keep their name with the suffix {idstr} added
    (e.g., LE_L3.1, H_L3.1).
    """

    def __init__(self,
                 df: DataFrame,
                 fluxcol: str,
                 basevar: str,
                 gapfill_storage_term: bool = True,
                 idstr: str = 'L3.1',
                 set_storage_to_zero: bool = False,
                 strgcol: str | None = None,
                 screen_storage_term: bool = False,
                 storage_screening: dict | None = None,
                 concentration_col: str | None = None,
                 restart_screening: dict | None = None,
                 concentration_valid: str | pd.Series | None = None,
                 screen_storage_outliers: bool = False,
                 storage_outlier_screening: dict | None = None):
        """Initialize the storage corrector.

        Args:
            df: DataFrame with flux and storage term columns (e.g., 'FC' and 'SC_SINGLE').
            fluxcol: Name of the flux column to correct ('FC', 'LE', 'H', etc.).
                Used to auto-detect the storage variable.
            basevar: Name of the measured variable ('CO2', 'H2O', 'N2O', 'CH4').
                For logging; not used in calculations.
            gapfill_storage_term: If True, gap-fills missing storage values using a
                rolling median before adding the term to the flux. Default True.
                Set to False only if the storage column is already complete or you
                want to preserve NaN positions.
            idstr: Suffix for output columns (default 'L3.1'). Output is {fluxcol}{idstr}
                or NEE{idstr} for FC.
            set_storage_to_zero: If True, sets the storage term to zero instead of
                using measured or gap-filled storage data.  Use this for fluxes where
                no storage profile is available (e.g. H, LE at low-canopy sites) or
                when the single-point approximation is considered unreliable.
                No storage column is needed in ``df`` in this case.
                Default False.
            strgcol: Explicit name of the storage-term column in ``df``. Overrides
                the built-in auto-detection (FC -> SC_SINGLE, LE -> SLE_SINGLE,
                ...). Use this when your storage column does not follow the
                FLUXNET / Swiss FluxNet naming convention (e.g. ``'co2_strg'``
                from EddyPro full-output files, or a custom site-specific
                name). Default None (auto-detect).
            screen_storage_term: If True, remove spikes from the storage term before it
                is added to the flux, and fill them like missing values. A spike in the
                storage term would otherwise turn a good flux record into an outlier that
                the outlier tests of Level 3.2 remove, so the flux record would be lost.
                The screening is a Hampel filter on the double differences of the storage
                term (13 days, 5.5 sigma, day and night together, one pass). The double
                difference of a spike also flags its two neighbours, so the record at either
                end of a run of three or more flagged records is not counted as a spike. It
                removes isolated spikes only: more than ``max_run`` (3) spikes in a row are
                kept as measured, because they are a noisy period, not a spike. Each run of
                spikes, together with one record on either side, is replaced by the mean of
                its measured values. The block keeps its sum, the real concentration change
                across it, so the storage term stays balanced. A single spike is spread over
                three records, a concentration spike (+X, then -X) over four. Needs
                ``gapfill_storage_term=True``, so that every measured flux keeps a storage
                term. Default False.
            storage_screening: Settings that replace the defaults above, e.g.
                ``{'n_sigma': 7}``, ``{'repeat': True}`` or ``{'max_run': 5}``. The others go
                to the Hampel filter, see
                :class:`~diive.preprocessing.outlier_detection.hampel.Hampel`.
            concentration_col: The concentration the storage term is calculated from (e.g.
                ``'CO2_MOLAR_DENSITY'``). When given, the storage values after each gap in the
                concentration are discarded until the analyser has recovered, and filled like
                missing values. After a signal loss an analyser can restart with readings far
                from the real concentration that return to it over hours. The storage term is
                the change in concentration, so the return counts as a large storage flux of one
                sign, while the jump at the restart falls into the gap and is never counted: over
                years these one-sided returns add up to a large false sum. A record counts as
                recovered when its concentration is within ``n_sigma`` (3) robust standard
                deviations of the median concentration at the same time of day over
                ``window_days`` (7) days on either side; the storage values up to and including
                the first recovered record are discarded, at most ``max_records`` (48). The same
                holds before a gap (``before_gaps``, True): an analyser losing its signal can
                drift away from the real concentration, and the jump back falls into the gap, so
                the records before the gap that are not within the band are discarded too. A
                gap is at least ``min_gap`` (1) missing records. With ``skip_after_gaps``
                (0) set to n, the concentration of the first n records after each gap counts
                as missing too, for an analyser that is known to return slowly. Needs
                ``gapfill_storage_term=True``. Default None (no restart screening).
            restart_screening: Settings that replace the defaults above, e.g.
                ``{'n_sigma': 4, 'max_records': 24}``, ``{'before_gaps': False}`` or
                ``{'skip_after_gaps': 3}``.
            concentration_valid: Which concentration readings to use, as a boolean column of
                ``df`` or a boolean Series (True = valid). A reading marked False counts as
                missing: the storage values that use it (its own and that of the next record)
                are discarded (flag 3), and the restart screening treats it as part of a gap.
                Where a run of such storage values lies between two valid readings, the run is
                replaced by its mean: the measured values sum to the change between the two
                valid readings, so the invalid ones cancel out and the sum is kept. Other runs
                are filled with the rolling median. Use it for readings known to be wrong, e.g. an open-path analyser
                with a wet or blocked optical path (high AGC, rain), which can read tens of
                ppm too high and return to the real concentration only after the gap; the
                return would count as a one-sided storage flux. Records without a value in
                the mask count as valid. Needs ``concentration_col``. Default None.
            screen_storage_outliers: If True, screen the storage term as RFlux cleanFlux and
                FluxIT screen the CO2 storage term, before it is added to the flux. First,
                values outside the plausible range of the storage term are removed
                (``STORAGE_LIMITS``: SC -100 to 70 umol m-2 s-1, SLE and SH -100 to 100
                W m-2). Second, values more than ``iqr_factor`` (3) interquartile ranges below
                the lower or above the upper hinge of all values at the same time of day are
                removed (the hinges as in R ``boxplot.stats``). Third, each removed value is
                linearly interpolated from the nearest values before and after it, if these two
                are at most ``interpolation_limit`` ('2h') apart (flag 4). The others are filled
                with the rolling median (flag 5), or stay missing without
                ``gapfill_storage_term``. Values missing in the input are not interpolated.
                Unlike FluxIT, the interpolation has a limit and the screen can also run for SLE
                and SH, where most of the removed values can be real. Only for FC, LE and H, unless ``storage_outlier_screening`` gives
                ``limits``. Runs after the restart screening and before the spike screening
                (``screen_storage_term``). Default False.
            storage_outlier_screening: Settings that replace the defaults above, e.g.
                ``{'limits': (-50, 50)}``, ``{'iqr_factor': 4}`` or
                ``{'interpolation_limit': None}`` (no limit, as FluxIT).

        Attributes:
            results: DataFrame with corrected flux and gap-filling info.
            flux_corrected_col: Name of the corrected flux column.
            gapfilled_strgcol: Name of the gap-filled storage column (if enabled).
            flag_isgapfilled: Flag column (0=original, 1=gap-filled because missing,
                2=replaced by the screening with the mean of its block, 3=discarded after an
                analyser restart and gap-filled, 4=removed by the outlier screen and
                interpolated, 5=removed by the outlier screen and gap-filled).
            storage_out_of_range_: Timestamps of the storage values outside the plausible
                range (``screen_storage_outliers``).
            storage_iqr_outliers_: Timestamps of the storage values beyond the interquartile
                range test.
            storage_interpolated_: Timestamps of the removed values that were interpolated.
            storage_outliers_: Timestamps of the spikes the screening found.
            storage_replaced_: Timestamps of the values it replaced: the spikes and one
                record on either side.
            storage_restarts_: Timestamps of the first record after each gap whose
                concentration had not recovered (a restart with a transient).
            storage_discarded_: Timestamps of the measured storage values discarded after
                the restarts, and where they use an invalid concentration reading.
            storage_invalid_: Timestamps of the concentration readings set aside by
                ``concentration_valid`` and ``skip_after_gaps``.
        """
        self.df = df.copy()
        self.fluxcol = fluxcol
        self.basevar = basevar
        self.gapfill_storage_term = gapfill_storage_term
        self.idstr = validate_id_string(idstr=idstr)
        # Storage-column resolution: when the user supplies an explicit
        # ``strgcol`` we trust it (and only validate it exists in df). This
        # path skips the auto-detect hardcoded-name lookup entirely so
        # fluxcols that aren't in the auto-detect table (e.g. EddyPro
        # full-output ``co2_flux``) still work.
        if strgcol is not None:
            if strgcol not in df.columns and not set_storage_to_zero:
                raise KeyError(
                    f"strgcol={strgcol!r} not found in df. "
                    f"Available columns: {list(df.columns)}"
                )
            self.strgcol = strgcol
            self.flux_corrected_col = (
                f'NEE{self.idstr}' if self.fluxcol == 'FC'
                else f"{self.fluxcol}{self.idstr}"
            )
        else:
            self.flux_corrected_col, self.strgcol = self._detect_storage_var()
        # The storage column is read only when the storage term is actually
        # used. With set_storage_to_zero=True it never is, so a missing column
        # must not be an error: that flag exists exactly for fluxes without a
        # storage profile (H, LE). Drop the name so the rest of the class knows
        # there is no storage column to read or show.
        if set_storage_to_zero and self.strgcol not in df.columns:
            self.strgcol = None
        # Note: this class deliberately does NOT emit a 'storage missing'
        # quality-test flag (i.e. no FLAG_..._TEST column tied to NaN in the
        # corrected flux). Whether a storage term was measured or gap-filled
        # is provenance, not a quality criterion — captured by the
        # FLAG_..._ISFILLED column when gap-fill is enabled. Quality
        # aggregation at L3.1 inherits the L2 flags via FlagQCF.
        self.set_storage_to_zero = set_storage_to_zero
        if screen_storage_term and not gapfill_storage_term and not set_storage_to_zero:
            raise ValueError("screen_storage_term=True needs gapfill_storage_term=True: the removed "
                             "storage values must be filled, or their flux records are lost.")
        self.screen_storage_term = screen_storage_term and not set_storage_to_zero
        screening = {'window_length': '13D', 'n_sigma': 5.5, 'use_differencing': True,
                     'separate_day_night': False, 'repeat': False, 'max_run': 3,
                     **(storage_screening or {})}
        self._screening_repeat = screening.pop('repeat')
        self._screening_max_run = screening.pop('max_run')
        self.storage_screening = screening
        self.storage_outliers_ = pd.DatetimeIndex([])
        self.storage_replaced_ = pd.DatetimeIndex([])

        if concentration_col is not None and not set_storage_to_zero:
            if concentration_col not in df.columns:
                raise KeyError(f"concentration_col={concentration_col!r} not found in df.")
            if not gapfill_storage_term:
                raise ValueError("concentration_col needs gapfill_storage_term=True: the discarded "
                                 "storage values must be filled, or their flux records are lost.")
        self.concentration_col = None if set_storage_to_zero else concentration_col
        self.restart_screening = {'min_gap': 1, 'window_days': 7, 'n_sigma': 3.0,
                                  'max_records': 48, 'before_gaps': True, 'skip_after_gaps': 0,
                                  **(restart_screening or {})}
        if concentration_valid is not None and not set_storage_to_zero:
            if self.concentration_col is None:
                raise ValueError("concentration_valid needs a concentration_col.")
            if isinstance(concentration_valid, str) and concentration_valid not in df.columns:
                raise KeyError(f"concentration_valid={concentration_valid!r} not found in df.")
        self.concentration_valid = None if set_storage_to_zero else concentration_valid
        self.storage_restarts_ = pd.DatetimeIndex([])
        self.storage_discarded_ = pd.DatetimeIndex([])
        self.storage_invalid_ = pd.DatetimeIndex([])
        self._bridged = pd.Series(dtype=float)

        outlier_screening = {'iqr_factor': 3.0, 'interpolation_limit': '2h',
                             **(storage_outlier_screening or {})}
        if outlier_screening.get('limits') is None:
            outlier_screening['limits'] = STORAGE_LIMITS.get(self.fluxcol)
        if outlier_screening['limits'] is not None:
            lo, hi = outlier_screening['limits']
            outlier_screening['limits'] = (float(lo), float(hi))
        self.storage_outlier_screening = outlier_screening
        self.screen_storage_outliers = bool(screen_storage_outliers) and not set_storage_to_zero
        if self.screen_storage_outliers and outlier_screening['limits'] is None:
            info(f"No outlier screen of the storage term for {self.fluxcol}: it has no range "
                 f"in STORAGE_LIMITS. Give 'limits' in storage_outlier_screening to screen it.")
            self.screen_storage_outliers = False
        self.storage_out_of_range_ = pd.DatetimeIndex([])
        self.storage_iqr_outliers_ = pd.DatetimeIndex([])
        self.storage_interpolated_ = pd.DatetimeIndex([])
        self._outlier_screened = None

        # Name of gapfilled storage column and its flag
        self.gapfilled_strgcol = None
        # self.gapfilled_strgcol = f"{self.strgcol}_gfRF{self.idstr}"
        self.flag_isgapfilled = None
        # self.flag_isgapfilled = f"FLAG_{self.gapfilled_strgcol}_ISFILLED"

        self._results = None

    @property
    def results(self) -> DataFrame:
        """Return results as dataframe"""
        if not isinstance(self._results, DataFrame):
            raise Exception('Results for storage are empty')
        return self._results

    def storage_correction(self):
        """Calculate the corrected flux with storage term added.

        Extracts the measured flux and storage term, optionally gap-fills any
        missing storage values, then adds the storage term to the flux.

        Creates three output columns:
            - {flux_corrected_col}: the corrected flux
            - {gapfilled_strgcol}: gap-filled storage (if gap-filling enabled)
            - {flag_isgapfilled}: flag indicating which values were filled (0=original, 1=filled)

        If storage is missing and gap-filling is disabled, the output will be NaN.
        With gap-filling, it uses an expanding rolling median to fill gaps.

        Results are stored in `self.results`.
        """
        if self.set_storage_to_zero:
            info(f"Calculating storage-corrected flux {self.flux_corrected_col} "
                 f"from flux {self.fluxcol} + storage term set to zero")
        else:
            info(f"Calculating storage-corrected flux {self.flux_corrected_col} "
                 f"from flux {self.fluxcol} + storage term {self.strgcol}")

        # Collect flux and storage term data. There is no storage column when
        # the storage term is set to zero for a flux without a storage profile.
        cols = [self.fluxcol] if self.strgcol is None else [self.fluxcol, self.strgcol]
        self._results = self.df[cols].copy()

        if not self.set_storage_to_zero:
            if self.concentration_col is not None:
                self._screen_restarts()
            if self.screen_storage_outliers:
                self._screen_storage_outliers()
            if self.screen_storage_term:
                self._screen_storage_term()
            # Gap-fill storage term
            if self.gapfill_storage_term:
                gapfilled_df = self._gapfill_storage_term()
                self._results = pd.concat([self._results, gapfilled_df], axis=1)

                # Add gapfilled storage term to flux data
                self._results[self.flux_corrected_col] = self._results[self.fluxcol].add(
                    self._results[self.gapfilled_strgcol])
            else:
                # Add original (non-gapfilled) storage term to flux, this can result in NaNs.
                # After the outlier screen: the screened term, removed values that were not
                # interpolated are missing.
                strg = (self._outlier_screened if self._outlier_screened is not None
                        else self._results[self.strgcol])
                self._results[self.flux_corrected_col] = self._results[self.fluxcol].add(strg)
        else:
            # Add custom, constant storage value to all fluxes
            self._results[self.flux_corrected_col] = self._results[self.fluxcol].add(0)

    def report(self):
        """Print a summary of the storage correction.

        Shows data availability (how many flux and storage records exist), the impact
        of missing storage values, and gap-filling results if enabled. For gap-filled
        data, compares statistics (median, percentiles) between original and filled
        values and shows what fraction of the output came from each source.
        """
        rule(f"Storage Correction: {self.flux_corrected_col}")

        n_flux = len(self.results[self.fluxcol].dropna())

        if self.set_storage_to_zero:
            # No storage term was used, so storage availability and gap-filling
            # statistics do not apply.
            info(f"Measured flux: {n_flux:,}  |  Storage term set to zero for all records")
            return

        # Check missing storage for measured fluxes
        _subset = pd.concat([self.results[self.fluxcol], self.results[self.strgcol]], axis=1)
        _subset = _subset.dropna(subset=[self.fluxcol])
        n_orig_missing_strg = _subset[self.strgcol].isnull().sum()
        n_storageterm = len(_subset) - n_orig_missing_strg  # Storage available for flux records

        if not self.gapfilled_strgcol:
            # No gap-filling case
            perc_lost = (n_orig_missing_strg / n_flux * 100) if n_flux > 0 else 0
            info(f"Measured flux: {n_flux:,}  |  Storage available: {n_storageterm:,}  |  Missing: {n_orig_missing_strg:,}")
            info(f"[yellow]Without gap-filling: {perc_lost:.1f}% of storage values missing ({n_orig_missing_strg} records)[/yellow]")
        else:
            # Gap-filling enabled
            locs_fluxmissing = self.results[self.fluxcol].isnull()
            fluxavailable = self.results[~locs_fluxmissing].copy()
            locs_isfilled = fluxavailable[self.flag_isgapfilled] >= 1  # 1 missing, 2 screened
            locs_isorig = fluxavailable[self.flag_isgapfilled] == 0

            n_isfilled = len(fluxavailable[locs_isfilled])
            n_isorig = len(fluxavailable[locs_isorig])
            n_flux_corrected = len(fluxavailable[self.flux_corrected_col].dropna())
            n_filled_missing = int((fluxavailable[self.flag_isgapfilled] == 1).sum())
            perc_recovered = (n_filled_missing / n_orig_missing_strg * 100) if n_orig_missing_strg > 0 else 0

            info(f"Measured flux: {n_flux:,}  |  Storage available: {n_storageterm:,}  |  Missing: {n_orig_missing_strg:,}")
            info(f"Gap-fill: recovered {n_filled_missing:,}  |  Recovery rate: {perc_recovered:.1f}%")
            n_screened = int((fluxavailable[self.flag_isgapfilled] == 2).sum())
            if self.screen_storage_term:
                n_spikes = int(fluxavailable.index.isin(self.storage_outliers_).sum())
                info(f"Screening: {n_spikes:,} storage spike(s) at measured fluxes, {n_screened:,} "
                     f"value(s) replaced by the mean of their block")
            if self.screen_storage_outliers:
                n_interp = int((fluxavailable[self.flag_isgapfilled] == 4).sum())
                n_filled = int((fluxavailable[self.flag_isgapfilled] == 5).sum())
                info(f"Outlier screen: {n_interp + n_filled:,} value(s) removed at measured fluxes, "
                     f"{n_interp:,} interpolated, {n_filled:,} filled with the rolling median")
            if self.concentration_col is not None:
                n_discarded = int((fluxavailable[self.flag_isgapfilled] == 3).sum())
                info(f"Restarts: {n_discarded:,} storage value(s) at measured fluxes discarded "
                     f"after {len(self.storage_restarts_):,} analyser restart(s) or at "
                     f"{len(self.storage_invalid_):,} invalid concentration reading(s), and filled")
            info(f"Output corrected flux: {n_flux_corrected:,}  ({n_isorig} original + {n_isfilled} gap-filled)")

            # Statistics if gap-filled values exist
            if n_isfilled > 0:
                try:
                    filledstats = sstats(fluxavailable[locs_isfilled][self.gapfilled_strgcol])
                    measuredstats = sstats(fluxavailable[locs_isorig][self.gapfilled_strgcol])

                    fluxstats = sstats(fluxavailable[self.fluxcol])
                    correctedstats = sstats(fluxavailable[self.flux_corrected_col])

                    cols_to_show = ['MEDIAN', 'P01', 'P99']
                    orig_strg = measuredstats.T[cols_to_show].iloc[0]
                    filled_strg = filledstats.T[cols_to_show].iloc[0]
                    flux_orig = fluxstats.T[cols_to_show].iloc[0]
                    flux_corr = correctedstats.T[cols_to_show].iloc[0]

                    detail(f"Flux            median={flux_orig['MEDIAN']:>7.2f}  P01={flux_orig['P01']:>7.2f}  P99={flux_orig['P99']:>7.2f}")
                    detail(f"Corrected flux  median={flux_corr['MEDIAN']:>7.2f}  P01={flux_corr['P01']:>7.2f}  P99={flux_corr['P99']:>7.2f}")
                    detail(f"Orig storage    median={orig_strg['MEDIAN']:>7.2f}  P01={orig_strg['P01']:>7.2f}  P99={orig_strg['P99']:>7.2f}")
                    detail(f"Filled storage  median={filled_strg['MEDIAN']:>7.2f}  P01={filled_strg['P01']:>7.2f}  P99={filled_strg['P99']:>7.2f}")
                except (KeyError, IndexError, AttributeError):
                    pass

    def _screen_storage_term(self) -> None:
        """Find isolated spikes in the storage term with a Hampel filter.

        Each run of flagged records loses one record at either end, the neighbours that the
        double difference of a spike flags too. Runs of one or two records are kept whole.
        Runs with more than ``max_run`` spikes left stay as measured.
        ``_gapfill_storage_term`` replaces each run of spikes, with one record on either side,
        by its mean (flag 2). The original storage column in the results keeps the measured
        values.
        """
        from diive.preprocessing.outlier_detection.hampel import Hampel
        strg = self._measured_storage()
        if strg.notna().sum() < 3:
            return
        ham = Hampel(series=strg.copy(), **self.storage_screening)
        ham.calc(repeat=self._screening_repeat)
        flagged = (ham.overall_flag == 2).reindex(strg.index, fill_value=False)
        # The double difference of a spike also leaves the band at the two neighbours, so a
        # run of flagged records is the spikes plus one record at either end: 3 records for
        # a single spike, 4 for a concentration spike (+X, then -X). The core, the run without
        # its two ends, holds the spikes. In a run of one or two records the neighbours stayed
        # within the band (or the run starts at a gap), so all of it is core. The block of
        # _screened_block_means adds one record on either side of the core again, so the ends
        # are still replaced.
        run_id = (flagged != flagged.shift()).cumsum()
        run_len = flagged.groupby(run_id).transform('size')
        pos = flagged.groupby(run_id).cumcount()
        long_run = run_len > 2
        core = flagged & ~(long_run & ((pos == 0) | (pos == run_len - 1)))
        core_len = run_len.where(~long_run, run_len - 2)
        # Only isolated spikes: more than max_run spikes in a row stay as measured.
        keep = core & (core_len <= self._screening_max_run)
        self.storage_outliers_ = strg.index[keep.to_numpy()]
        info(f"Storage term {self.strgcol}: {len(self.storage_outliers_):,} spike(s) found "
             f"({100 * len(self.storage_outliers_) / max(strg.notna().sum(), 1):.2f} % of the "
             f"measured storage values)")

    def _measured_storage(self) -> pd.Series:
        """The measured storage term without the values discarded after analyser restarts.

        After the outlier screen: without the values it removed, with the interpolated ones.
        """
        if self._outlier_screened is not None:
            return self._outlier_screened.copy()
        strg = self._results[self.strgcol]
        return strg.where(~strg.index.isin(self.storage_discarded_))

    def _screen_storage_outliers(self) -> None:
        """Remove storage values outside the plausible range and beyond the interquartile range
        test of their time of day, and interpolate them where the valid neighbours are close.

        RFlux cleanFlux and FluxIT (``screen_storage``) screen the CO2 storage term this way.
        The hinges are computed from the values within the range. The result is the storage
        term that the later steps use (``_measured_storage``). The original storage column in
        the results keeps the measured values.
        """
        import numpy as np
        s = self.storage_outlier_screening
        self._outlier_screened = None  # a second run starts from the measured values
        strg = self._measured_storage()
        lo, hi = s['limits']
        out_of_range = (strg < lo) | (strg > hi)
        x = strg.where(~out_of_range)
        # The time of day of each record: the groups of cleanFlux's per-half-hour boxplots.
        valid = x.dropna()
        tod = valid.index.hour * 60 + valid.index.minute
        beyond = pd.Series(False, index=x.index)
        f = float(s['iqr_factor'])
        for _, g in valid.groupby(tod):
            lower, upper = _hinges(g.to_numpy())
            iqr = upper - lower
            beyond.loc[g.index] = ((g < lower - f * iqr) | (g > upper + f * iqr)).to_numpy()
        x = x.where(~beyond)
        removed = (out_of_range | beyond).to_numpy()

        # Linear interpolation in time between the nearest valid values before and after.
        valid = x.dropna()
        interpolated = np.zeros(len(x), dtype=bool)
        if len(valid) >= 2 and removed.any():
            vt = valid.index.to_numpy().astype('datetime64[ns]').astype(np.int64)
            vv = valid.to_numpy(dtype=float)
            pos = np.flatnonzero(removed)
            rt = x.index.to_numpy()[pos].astype('datetime64[ns]').astype(np.int64)
            nxt = np.searchsorted(vt, rt)
            inside = (nxt > 0) & (nxt < len(vt))
            pos, rt, nxt = pos[inside], rt[inside], nxt[inside]
            t0, t1 = vt[nxt - 1], vt[nxt]
            if s['interpolation_limit'] is not None:
                close = (t1 - t0) <= pd.Timedelta(s['interpolation_limit']).value
                pos, rt, t0, t1, nxt = pos[close], rt[close], t0[close], t1[close], nxt[close]
            v0, v1 = vv[nxt - 1], vv[nxt]
            values = x.to_numpy(dtype=float).copy()
            values[pos] = v0 + (v1 - v0) * (rt - t0) / (t1 - t0)
            x = pd.Series(values, index=x.index, name=x.name)
            interpolated[pos] = True

        self.storage_out_of_range_ = x.index[out_of_range.to_numpy()]
        self.storage_iqr_outliers_ = x.index[beyond.to_numpy()]
        self.storage_interpolated_ = x.index[interpolated]
        self._outlier_screened = x
        limit = s['interpolation_limit']
        n_removed = int(removed.sum())
        info(f"Storage term {self.strgcol}: {len(self.storage_out_of_range_):,} value(s) outside "
             f"{lo:g} to {hi:g}, {len(self.storage_iqr_outliers_):,} beyond {f:g} interquartile "
             f"ranges of their time of day removed; {int(interpolated.sum()):,} interpolated"
             f"{f' (neighbours at most {limit} apart)' if limit is not None else ''}, "
             f"{n_removed - int(interpolated.sum()):,} left to the gap-filling")

    def _screen_restarts(self) -> None:
        """Find the storage values after a gap in the concentration, until the analyser recovered,
        and (``before_gaps``) those before a gap where it had drifted away.

        ``_gapfill_storage_term`` fills them (flag 3); the original storage column in the
        results keeps the measured values.
        """
        import numpy as np
        s = self.restart_screening
        strg = self._results[self.strgcol]
        conc = self.df[self.concentration_col].reindex(strg.index).astype(float)
        measured = conc.notna()
        if self.concentration_valid is not None:
            conc = conc.where(self._concentration_valid_mask(strg.index))

        def gap_ends(missing):
            run_len = missing.groupby((missing != missing.shift()).cumsum()).transform('size')
            return run_len, (~missing & missing.shift(1, fill_value=False)
                             & (run_len.shift(1, fill_value=0) >= s['min_gap']))

        missing = conc.isna()
        run_len, gap_end = gap_ends(missing)
        if int(s['skip_after_gaps']) > 0:
            skip = np.zeros(len(conc), dtype=bool)
            miss = missing.to_numpy()
            for start in np.flatnonzero(gap_end.to_numpy()):
                for i in range(start, min(start + int(s['skip_after_gaps']), len(conc))):
                    if miss[i]:
                        break
                    skip[i] = True
            conc = conc.where(~skip)
            missing = conc.isna()
            run_len, gap_end = gap_ends(missing)
        # Readings the mask or the skip set aside. The storage value of such a record and that of
        # the next record use the reading, so both are discarded below.
        invalid = measured & missing

        ref, scale = self._time_of_day_reference(conc, int(s['window_days']))
        # Without a reference (too few days) the record cannot be judged and counts as recovered.
        recovered = ((conc - ref).abs() <= s['n_sigma'] * scale) | ref.isna() | scale.isna()

        miss, ok = missing.to_numpy(), recovered.to_numpy()
        discard = np.zeros(len(conc), dtype=bool)
        # Before a gap: an analyser losing its signal can drift away from the real concentration;
        # the drift is counted, the jump back falls into the gap. Its records are discarded too.
        gap_start = (~missing & missing.shift(-1, fill_value=False)
                     & (run_len.shift(-1, fill_value=0) >= s['min_gap']))
        if s['before_gaps']:
            for end in np.flatnonzero(gap_start.to_numpy()):
                for i in range(end, max(end - int(s['max_records']), -1), -1):
                    if miss[i] or ok[i]:
                        break
                    discard[i] = True
        restarts, n_capped = [], 0
        for start in np.flatnonzero(gap_end.to_numpy()):
            if not ok[start]:
                restarts.append(start)
            for i in range(start, min(start + int(s['max_records']), len(conc))):
                if miss[i]:
                    break
                # The storage value of the first recovered record still uses the concentration
                # before it, so it is discarded too.
                discard[i] = True
                if ok[i]:
                    break
            else:  # neither recovered nor another gap within max_records
                n_capped += 1
        uses_invalid = (invalid | invalid.shift(1, fill_value=False)) & strg.notna()
        discard |= uses_invalid.to_numpy()
        discard &= strg.notna().to_numpy()
        self._bridged = self._bridge_invalid(strg, conc, uses_invalid)
        self.storage_restarts_ = strg.index[restarts]
        self.storage_discarded_ = strg.index[discard]
        self.storage_invalid_ = strg.index[invalid.to_numpy()]
        if len(self.storage_invalid_):
            info(f"Storage term {self.strgcol}: {len(self.storage_invalid_):,} reading(s) of "
                 f"{self.concentration_col} set aside as invalid")
        info(f"Storage term {self.strgcol}: {len(self.storage_restarts_):,} analyser restart(s) "
             f"after a gap in {self.concentration_col}; {len(self.storage_discarded_):,} storage "
             f"value(s) discarded where the concentration was off or invalid next to a gap")
        if n_capped:
            warn(f"Storage term {self.strgcol}: after {n_capped} restart(s) the concentration had "
                 f"not recovered within {s['max_records']} records; the screening stopped there.")

    @staticmethod
    def _bridge_invalid(strg: pd.Series, conc: pd.Series, uses_invalid: pd.Series) -> pd.Series:
        """Replacement values for the storage values that use invalid readings, where the stretch
        lies between two valid readings.

        Over a run of consecutive storage values, the measured values sum to the concentration
        change from the reading before the run to its last reading. If both of these are valid,
        the invalid readings in between cancel out of the sum, so the run is replaced by its mean
        (as a linear interpolation of the concentration would give). Runs next to a gap, where one
        end is not a valid reading, are left to the rolling median.
        """
        run_id = (uses_invalid != uses_invalid.shift()).cumsum()
        out = []
        for _, run in strg[uses_invalid].groupby(run_id[uses_invalid]):
            i, j = strg.index.get_loc(run.index[0]), strg.index.get_loc(run.index[-1])
            if i > 0 and pd.notna(conc.iloc[i - 1]) and pd.notna(conc.iloc[j]):
                out.append(pd.Series(run.mean(), index=run.index))
        return pd.concat(out) if out else pd.Series(dtype=float)

    def _concentration_valid_mask(self, index: pd.DatetimeIndex) -> pd.Series:
        """``concentration_valid`` on ``index``; records without a value in it count as valid."""
        v = self.df[self.concentration_valid] if isinstance(self.concentration_valid, str) \
            else self.concentration_valid
        return v.reindex(index).astype('boolean').fillna(True).astype(bool)

    @staticmethod
    def _time_of_day_reference(conc: pd.Series, window_days: int) -> tuple[pd.Series, pd.Series]:
        """Median and robust standard deviation (1.4826 MAD) of the concentration at the same
        time of day, over ``window_days`` days on either side."""
        day = conc.index.normalize()
        tod = conc.index - day
        mat = pd.Series(conc.to_numpy(), index=pd.MultiIndex.from_arrays([day, tod])).unstack()
        mat = mat.reindex(pd.date_range(mat.index.min(), mat.index.max(), freq='D'))
        roll = dict(window=2 * window_days + 1, center=True, min_periods=3)
        med = mat.rolling(**roll).median()
        mad = (mat - med).abs().rolling(**roll).median() * 1.4826
        rows, cols = med.index.get_indexer(day), med.columns.get_indexer(tod)
        return (pd.Series(med.to_numpy()[rows, cols], index=conc.index),
                pd.Series(mad.to_numpy()[rows, cols], index=conc.index))

    def screening_summary(self, gain: float = 1.0) -> dict:
        """Numbers that show whether the screened and filled storage term still makes sense.

        On the records with a measured flux, compares the storage term without screening
        (measured values, gaps filled) with the one used (spikes replaced as well):

        - ``spikes``: number of spikes the screening found at measured fluxes.
        - ``replaced``: number of values replaced there (the spikes and their neighbours).
        - ``restarts``, ``discarded``: number of analyser restarts with a transient, and of
          storage values discarded after them at measured fluxes (with a ``concentration_col``).
        - ``outliers``, ``interpolated``: number of values the outlier screen removed at measured
          fluxes, and how many of them were interpolated (``screen_storage_outliers``).
        - ``spikes_negative``: share of the spikes below zero. Real storage spikes have both
          signs; a large negative share in the morning hints at the real morning release being
          cut.
        - ``sum_unscreened``, ``sum_used``: the sums of the two versions, times ``gain``
          (``12.011e-6 * 1800`` gives gC m-2 for a 30-min CO2 storage term in umol m-2 s-1).
          Over a year the storage term should sum to about zero. Their difference is the
          direct effect of the screening on the sum of the flux.
        - ``daily_abs_median_unscreened``, ``daily_abs_median_used``: median of the absolute
          daily sums, times ``gain``. Lower means the daily balance improved.

        Needs ``screen_storage_term=True``, ``screen_storage_outliers=True`` or a
        ``concentration_col``, and a finished ``storage_correction()``.
        """
        d = self._screening_frame()
        spikes = d['spike']
        days = d.index.normalize()
        daily_unscreened = (d['unscreened'] * gain).groupby(days).sum(min_count=1)
        daily_used = (d['used'] * gain).groupby(days).sum(min_count=1)
        return {
            'spikes': int(spikes.sum()),
            'replaced': int(d['replaced'].sum()),
            'restarts': len(self.storage_restarts_),
            'discarded': int(d['discarded'].sum()),
            'outliers': int(d['outlier'].sum()),
            'interpolated': int(d['interpolated'].sum()),
            'spikes_negative': float((d.loc[spikes, 'unscreened'] < 0).mean()) if spikes.any() else float('nan'),
            'sum_unscreened': float(d['unscreened'].sum() * gain),
            'sum_used': float(d['used'].sum() * gain),
            'daily_abs_median_unscreened': float(daily_unscreened.abs().median()),
            'daily_abs_median_used': float(daily_used.abs().median()),
        }

    def _screening_frame(self) -> DataFrame:
        """Storage term at the records with a measured flux: unscreened, used, replaced, discarded
        after a restart, spikes."""
        screened = (self.screen_storage_term or self.screen_storage_outliers
                    or self.concentration_col is not None)
        if not screened or self.gapfilled_strgcol is None:
            raise RuntimeError("Needs screen_storage_term=True, screen_storage_outliers=True or a "
                               "concentration_col, and storage_correction() first.")
        r = self.results
        r = r[r[self.fluxcol].notna()]
        flag = r[self.flag_isgapfilled]
        # Without screening the replaced and discarded records would carry their measured value.
        unscreened = r[self.gapfilled_strgcol].where(flag < 2, r[self.strgcol])
        return DataFrame({'unscreened': unscreened, 'used': r[self.gapfilled_strgcol],
                          'replaced': flag == 2, 'discarded': flag == 3,
                          'spike': r.index.isin(self.storage_outliers_),
                          'outlier': flag.isin([4, 5]), 'interpolated': flag == 4})

    def plot_screening(self, gain: float = 1.0, units: str = '', showplot: bool = True):
        """Check the screened and filled storage term in three panels.

        1. Mean daily cycle of the storage term with and without screening. The real cycle is
           positive at night, when CO2 builds up, and negative in the morning, when it is released.
           If the screened line flattens the morning dip, the screening cut real signal.
        2. Spikes by hour of the day, positive above and negative below zero. Real spikes spread
           over the day with both signs.
        3. Cumulative sum of both versions over the record (times ``gain``). The storage term
           should sum to about zero over a year; the gap between the lines is the direct effect of
           the screening on the sum of the flux.

        Args:
            gain: Factor for the cumulative sums, e.g. ``12.011e-6 * 1800`` for gC m-2.
            units: Unit of the cumulative sums.
            showplot: Call ``plt.show()`` after drawing.
        """
        import numpy as np
        import diive.core.plotting.styles.chainplots as cp
        from diive.core.plotting.plotfuncs import nice_date_ticks

        d = self._screening_frame()
        summary = self.screening_summary(gain=gain)
        hour = d.index.hour + d.index.minute / 60
        fig = plt.figure(facecolor='white', figsize=(16, 5.6), layout='constrained')
        gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.4])
        ax_diel, ax_hour, ax_cum = (fig.add_subplot(gs[0, i]) for i in range(3))

        for col, color, label, width in (('unscreened', cp.KEPT, 'without screening', 2.6),
                                         ('used', cp.CLEANED, 'used (screened, filled)', 1.8)):
            diel = d[col].groupby(hour).mean()
            ax_diel.plot(diel.index, diel.to_numpy(), color=color, linewidth=width, label=label)
        ax_diel.axhline(0, color=cp.INK, linewidth=0.7, alpha=0.5)
        ax_diel.set_xlim(0, 24)
        ax_diel.set_xticks(range(0, 25, 3))
        ax_diel.set_xlabel('hour of the day')
        ax_diel.set_ylabel(f'mean {self.strgcol}')
        cp.style_axes(ax_diel)
        cp.panel_label(ax_diel, "Mean daily cycle")
        ax_diel.legend(loc='lower right', frameon=False, fontsize=8.5)

        removed = d.loc[d['spike'], 'unscreened']
        rh = removed.index.hour + removed.index.minute / 60
        bins = np.arange(0, 24.5, 1)
        pos = np.histogram(rh[removed.to_numpy() >= 0], bins=bins)[0]
        neg = np.histogram(rh[removed.to_numpy() < 0], bins=bins)[0]
        ax_hour.bar(bins[:-1] + 0.5, pos, width=0.85, color=cp.TEST_COLORS[0], label='positive')
        ax_hour.bar(bins[:-1] + 0.5, -neg, width=0.85, color=cp.TEST_COLORS[3], label='negative')
        ax_hour.axhline(0, color=cp.INK, linewidth=0.7)
        ax_hour.set_xlim(0, 24)
        ax_hour.set_xticks(range(0, 25, 3))
        ax_hour.set_xlabel('hour of the day')
        ax_hour.set_ylabel('spikes (negative below zero)')
        cp.style_axes(ax_hour)
        cp.panel_label(ax_hour, "Spikes by hour")
        ax_hour.legend(loc='upper right', frameon=False, fontsize=8.5)

        for col, color, label, width in (('unscreened', cp.KEPT, 'without screening', 2.6),
                                         ('used', cp.CLEANED, 'used (screened, filled)', 1.8)):
            cum = (d[col] * gain).cumsum()
            ax_cum.plot(cum.index, cum.to_numpy(), color=color, linewidth=width, label=label)
        ax_cum.axhline(0, color=cp.INK, linewidth=0.7, alpha=0.5)
        ax_cum.set_ylabel(f"cumulative {self.strgcol}{f' ({units})' if units else ''}")
        cp.style_axes(ax_cum)
        cp.panel_label(ax_cum, "Cumulative sum")
        ax_cum.legend(loc='best', frameon=False, fontsize=8.5)
        nice_date_ticks(ax=ax_cum)

        u = f" {units}" if units else ""
        parts = []
        if self.concentration_col is not None:
            parts.append(f"{summary['restarts']:,} analyser restarts: {summary['discarded']:,} values "
                         f"discarded and filled")
        if self.screen_storage_term:
            negative = (f" ({100 * summary['spikes_negative']:.0f} % negative)"
                        if summary['spikes'] else "")
            parts.append(f"{summary['spikes']:,} spikes{negative}: {summary['replaced']:,} values "
                         f"replaced by their block mean")
        cp.figure_title(
            fig, f"Storage term screening: {self.strgcol}",
            ". ".join(parts) + f". Sum {summary['sum_unscreened']:,.1f} -> {summary['sum_used']:,.1f}{u}, "
            f"median absolute daily sum {summary['daily_abs_median_unscreened']:.2f} -> "
            f"{summary['daily_abs_median_used']:.2f}{u}. At measured fluxes.")
        self._fig = fig
        if showplot:
            plt.show()
        return fig

    def _screened_block_means(self) -> pd.Series:
        """The replacement values: for each spike block, the mean of its measured values.

        A block is a run of spikes plus one record on either side; blocks that touch merge. A
        neighbour without a measured value is a gap and stays out (the rolling median fills it).
        Replacing a block by its mean keeps its sum and removes the spike shape. A single spike
        is spread over three records. A concentration spike puts +X and -X into the storage
        term, next to each other (a block of four records) or, with a central difference, one
        record apart. Both lie in one block, which then becomes values near zero.
        """
        strg = self._measured_storage()
        flagged = pd.Series(strg.index.isin(self.storage_outliers_), index=strg.index)
        block = (flagged | flagged.shift(1, fill_value=False) | flagged.shift(-1, fill_value=False))
        block &= strg.notna()
        block_id = (block != block.shift()).cumsum()
        means = strg.where(block).groupby(block_id).transform('mean')
        return means[block.to_numpy()]

    def _gapfill_storage_term(self) -> DataFrame:
        """Fill missing storage values using a rolling median.

        Fills gaps by applying a rolling median with an expanding window: starts at
        window size 3, then 5, 7, 9, etc., until all missing values are covered.

        Returns a DataFrame with two columns:
            - {gapfilled_strgcol}: storage term with gaps filled
            - {flag_isgapfilled}: flag marking original (0) vs filled (1) values
        """

        # New columns
        self.gapfilled_strgcol = f"{self.strgcol}_gfRMED{self.idstr}"
        self.flag_isgapfilled = f"FLAG_{self.gapfilled_strgcol}_ISFILLED"

        # Generate temporary subset where all flux values are available and check for missing
        # storage. Each spike block gets the mean of its measured values (flag 2): the storage
        # term is the change in concentration, so the sum over the block is the real
        # concentration change across it, and keeping it keeps the balance.
        strg_series = self._measured_storage()  # values discarded after restarts are gaps
        replacement = self._screened_block_means()
        self.storage_replaced_ = replacement.index
        strg_series[self.storage_replaced_] = replacement
        # Stretches over invalid concentration readings between two valid ones: their mean (flag 3).
        bridged = getattr(self, '_bridged', pd.Series(dtype=float))
        if len(bridged):
            strg_series[bridged.index] = bridged
            info(f"Storage term {self.strgcol}: {len(bridged):,} value(s) over invalid readings "
                 f"between two valid ones replaced by the mean of their stretch")
        if len(self.storage_replaced_):
            info(f"Storage term {self.strgcol}: {len(self.storage_replaced_):,} value(s) replaced by "
                 f"the mean of their block (spikes and one record on either side)")
        gapfilled_df = pd.concat([self.results[self.fluxcol], self.results[self.strgcol]], axis=1)
        gapfilled_df[self.gapfilled_strgcol] = strg_series
        gapfilled_df[self.flag_isgapfilled] = 0
        gapfilled_df.loc[gapfilled_df.index.isin(self.storage_replaced_), self.flag_isgapfilled] = 2
        gapfilled_df = gapfilled_df.dropna(subset=[self.fluxcol])
        n_still_missing_strg = gapfilled_df[self.gapfilled_strgcol].isnull().sum()
        prev_n_still_missing_strg = n_still_missing_strg
        detail(f"Missing values for storage term {self.gapfilled_strgcol}: {n_still_missing_strg}")

        # Fill gaps with rolling median in expanding time window.
        # Two termination guards keep this from looping forever:
        #  - The rolling median requires min_periods=3 valid values within the
        #    window. If the storage column holds fewer than 3 valid values in
        #    total (all-NaN or very sparse), no window size can ever fill a gap,
        #    so skip the loop entirely and let the fallback below handle it.
        #  - Otherwise the window is capped at 2*len+1: a centered window that
        #    size already spans the entire series from any position, so once
        #    there are >=3 valid values the loop is guaranteed to fill every gap
        #    at or before the cap (it normally exits much earlier).
        n_total = len(strg_series)
        n_valid = int(strg_series.notna().sum())
        max_window = 2 * n_total + 1
        window_size = 0
        while n_valid >= 3 and n_still_missing_strg > 0 and window_size < max_window:
            window_size = 3 if window_size == 0 else window_size + 2
            rmedian = strg_series.rolling(window=window_size, center=True, min_periods=3).median()
            locs = gapfilled_df[self.gapfilled_strgcol].isnull()
            gapfilled_df.loc[locs, self.gapfilled_strgcol] = rmedian
            gapfilled_df.loc[locs, self.flag_isgapfilled] = 1
            n_still_missing_strg = gapfilled_df[self.gapfilled_strgcol].isnull().sum()
            if n_still_missing_strg < prev_n_still_missing_strg:
                detail(f"Gap-filling {self.strgcol} with rolling median "
                       f"(window={window_size})  |  still missing: {n_still_missing_strg}")
                prev_n_still_missing_strg = n_still_missing_strg

        # Every flux value must carry a storage term in the end. Whatever the
        # rolling median could not fill (sparse/all-NaN storage) falls back to 0,
        # i.e. no storage contribution, flagged as filled. Warn so it is not silent.
        if n_still_missing_strg > 0:
            locs = gapfilled_df[self.gapfilled_strgcol].isnull()
            n_fallback = int(locs.sum())
            gapfilled_df.loc[locs, self.gapfilled_strgcol] = 0.0
            gapfilled_df.loc[locs, self.flag_isgapfilled] = 1
            warn(f"Storage term '{self.strgcol}': {n_fallback} flux record(s) could not be "
                 f"gap-filled by rolling median (fewer than 3 valid storage values within "
                 f"reach); set to 0 so every flux value still carries a storage term.")

        # Values the outlier screen removed: interpolated (4) or filled like missing values (5).
        # A value the spike screening replaced afterwards keeps its flag 2.
        flag = gapfilled_df[self.flag_isgapfilled]
        removed = gapfilled_df.index.isin(self.storage_out_of_range_.union(self.storage_iqr_outliers_))
        interpolated = gapfilled_df.index.isin(self.storage_interpolated_)
        gapfilled_df.loc[interpolated & (flag == 0).to_numpy(), self.flag_isgapfilled] = 4
        gapfilled_df.loc[removed & ~interpolated & (flag == 1).to_numpy(), self.flag_isgapfilled] = 5
        # Filled like missing values, but marked: a measured value was discarded after a restart.
        gapfilled_df.loc[gapfilled_df.index.isin(self.storage_discarded_), self.flag_isgapfilled] = 3
        gapfilled_df = gapfilled_df[[self.gapfilled_strgcol, self.flag_isgapfilled]].copy()

        return gapfilled_df

    def _detect_storage_var(self) -> tuple[str, str]:
        """Auto-detect the storage variable name and set the output column name.

        Maps each flux type to its storage term (FC→SC_SINGLE, LE→SLE_SINGLE, etc.).
        CO2 flux (FC) gets special naming—it outputs as NEE—while other fluxes output
        with the suffix {idstr} appended (e.g., LE_L3.1, H_L3.1).

        Returns a tuple of (corrected_flux_column_name, storage_variable_name).
        Example: ('NEE_L3.1', 'SC_SINGLE') for FC.
        """

        flux_corrected_col = None

        if self.fluxcol == 'FC':
            flux_corrected_col = f'NEE{self.idstr}'

        # elif self.filetype == 'EDDYPRO-FULL-OUTPUT-CSV-30MIN':
        #     options = {
        #         'co2_flux': 'co2_strg',
        #         'h2o_flux': 'h2o_strg',
        #         'LE': 'LE_strg',
        #         'n2o_flux': 'n2o_strg',
        #         'ch4_flux': 'ch4_strg',
        #         'H': 'H_strg'
        #     }
        #     if self.fluxcol == 'co2_flux':
        #         flux_corrected_col = f'NEE{self.idstr}'

        strgcol = STORAGE_COLUMNS[self.fluxcol]
        if not flux_corrected_col:
            flux_corrected_col = f"{self.fluxcol}{self.idstr}"
        detail(f"Detected storage variable {strgcol} for {self.fluxcol}.")
        return flux_corrected_col, strgcol

    def showplot(self, maxflux: float = None):
        """Display a 5-panel heatmap of the storage correction.

        Shows the original flux, storage-corrected flux, original storage term,
        gap-filled storage term (if enabled), and the fill flag (0=original, 1=gap-filled).

        Layout is day-of-year (y-axis) vs hour-of-day (x-axis), making temporal
        patterns visible.

        Args:
            maxflux: Maximum absolute value for colorbar scaling. If None, scales to
                the 95th percentile. Pass the same value across multiple plots to
                keep colors consistent.
        """

        fig = plt.figure(facecolor='white', figsize=(20, 9))
        gs = gridspec.GridSpec(1, 5)  # rows, cols
        gs.update(wspace=0.3, hspace=0.3, left=0.06, right=0.94, top=0.9, bottom=0.1)
        ax_flux = fig.add_subplot(gs[0, 0])
        ax_flux_storage_corrected = fig.add_subplot(gs[0, 1], sharey=ax_flux)
        ax_storage_term = fig.add_subplot(gs[0, 2], sharey=ax_flux)
        ax_storage_term_gf = fig.add_subplot(gs[0, 3], sharey=ax_flux)
        ax_storage_term_flag = fig.add_subplot(gs[0, 4], sharey=ax_flux)

        if not maxflux:
            maxflux = self.results[self.fluxcol].abs().quantile(.95)
            maxstrg = (maxflux if self.strgcol is None
                       else self.results[self.strgcol].abs().quantile(.95))
        else:
            maxstrg = maxflux

        HeatmapDateTime(series=self.results[self.fluxcol]).plot(ax=ax_flux, vmin=-maxflux, vmax=maxflux,
                        cb_digits_after_comma=0)
        HeatmapDateTime(series=self.results[self.flux_corrected_col]).plot(ax=ax_flux_storage_corrected, vmin=-maxflux,
                        vmax=maxflux, cb_digits_after_comma=0)
        if not self.set_storage_to_zero:
            HeatmapDateTime(series=self.results[self.strgcol]).plot(ax=ax_storage_term, vmin=-maxstrg, vmax=maxstrg,
                            cb_digits_after_comma=1)
        else:
            _allzeros = pd.Series(0, index=self.results.index, name='zero_storage')
            HeatmapDateTime(series=_allzeros).plot(ax=ax_storage_term,
                            cb_digits_after_comma=0)
        if self.gapfilled_strgcol:
            HeatmapDateTime(series=self.results[self.gapfilled_strgcol]).plot(ax=ax_storage_term_gf, vmin=-maxstrg,
                            vmax=maxstrg,
                            cb_digits_after_comma=1)
            HeatmapDateTime(series=self.results[self.flag_isgapfilled]).plot(ax=ax_storage_term_flag,
                            cb_digits_after_comma=0)

        plt.setp(ax_flux_storage_corrected.get_yticklabels(), visible=False)
        plt.setp(ax_storage_term.get_yticklabels(), visible=False)
        plt.setp(ax_storage_term_gf.get_yticklabels(), visible=False)
        plt.setp(ax_storage_term_flag.get_yticklabels(), visible=False)

        ax_flux_storage_corrected.axes.get_yaxis().get_label().set_visible(False)
        ax_storage_term.axes.get_yaxis().get_label().set_visible(False)
        ax_storage_term_gf.axes.get_yaxis().get_label().set_visible(False)
        ax_storage_term_flag.axes.get_yaxis().get_label().set_visible(False)

        fig.show()
