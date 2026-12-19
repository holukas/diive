"""
QCF: OVERALL QUALITY CONTROL FLAG
=================================

Calculate overall quality flag (QCF) by combining multiple individual test flags
into a single quality indicator. Supports daytime/nighttime separation and USTAR
filtering scenarios.

Key concepts:
    - QCF flag values: 0 (good), 1 (marginal), 2 (poor/rejected)
    - Hard flags (value 2) indicate critical quality issues
    - Soft flags (value 1) indicate minor quality concerns
    - Flag sums drive the overall QCF decision logic

Typical workflow:
    1. Create FlagQCF instance with DataFrame containing individual test flags
    2. Call calculate() to compute QCF from flag combinations
    3. Access results via properties: flagqcf, filteredseries, filteredseries_hq
    4. Use reporting methods for diagnostics: report_qcf_series(), report_qcf_flags(),
       report_qcf_evolution()

Example:
    >>> import diive as dv, pandas as pd
    >>> df = pd.DataFrame({'NEE': [1.0, 2.0], 'FLAG_TEST1_L41_NEE_TEST': [0, 2]},
    ...                   index=pd.date_range('2024-06-01', periods=2, freq='30min'))
    >>> qcf = dv.qaqc.FlagQCF(df=df, target_col='NEE', idstr='_L41')
    >>> qcf.calculate(daytime_accept_qcf_below=2, nighttime_accept_qcf_below=2)

Part of the diive library: https://github.com/holukas/diive
"""

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas import DataFrame, Series
from rich import box
from rich.console import Group
from rich.table import Table
from rich.text import Text

from diive.core.base.flagbase import sum_flag_value
from diive.core.base.identify import identify_flagcols
from diive.core.funcs.funcs import validate_id_string
from diive.core.plotting.heatmap_datetime import HeatmapDateTime
from diive.core.times.times import describe_time_resolution
from diive.core.utils.console import console as _console, detail
from diive.preprocessing.qaqc.flags import MissingValues
from diive.variables import daytime_nighttime_flag_from_swinpot


def _fmt_n(n) -> str:
    """Count with thousands separators."""
    return f"{int(n):,}"


def _fmt_pct(n, total) -> str:
    """*n* as percentage of *total* with two decimals.

    Shares that would round to 0.00 or 100.00 without being 0 or all show as
    '<0.01' and '>99.99', so a single rejected record does not read as none.
    """
    if not total:
        return "-"
    p = 100 * n / total
    if 0 < p < 0.01:
        return "<0.01"
    if 99.99 < p < 100:
        return ">99.99"
    return f"{p:.2f}"


def _fmt_duration(index: pd.DatetimeIndex) -> str:
    """Time covered by the records in *index*: first to last plus one time step."""
    if len(index) < 2:
        return f"{len(index)} record"
    step = pd.Series(index[1:] - index[:-1]).mode().iloc[0]
    days = (index[-1] - index[0] + step) / pd.Timedelta('1D')
    return f"{days:,.1f} days" if days >= 1 else f"{days * 24:,.1f} hours"


def _test_label(col, series_name: str) -> str:
    """Short test name: without FLAG_, _TEST and a leading variable name."""
    name = str(col).removeprefix('FLAG_').removesuffix('_TEST')
    return name.removeprefix(f"{series_name}_")


def _report_table() -> Table:
    """Table in the style of the QCF reports. Rich falls back to ASCII lines on a cp1252 stdout."""
    return Table(box=box.SIMPLE_HEAD, show_edge=False, pad_edge=False, header_style="bold")


def _print_report(title: str, lines: list, table: Table = None) -> None:
    """Print a report as one block: bold title, info lines, then the table."""
    parts = [Text(title, style="bold")] + [Text(line) for line in lines]
    if table is not None:
        parts.append(table)
    _console.print(Group(*parts, Text("")))


class FlagQCF:
    """Calculate overall quality flag (QCF) from individual test flags.

    **REQUIRED:** Input DataFrame must contain individual test flag columns with
    naming pattern FLAG_*_TEST (e.g., FLAG_L41_NEE_RANGE_TEST, FLAG_L41_NEE_SONIC_TEST).
    Each test flag column must have values: 0=pass, 1=soft warning, 2=hard fail.

    This class automatically identifies all FLAG_*_TEST columns, counts hard/soft
    flags for each record, and calculates QCF based on flag sums. Supports optional
    daytime/nighttime separation and USTAR filtering scenarios.

    Flags: 0=pass, 1=soft (minor), 2=hard (critical). Sums add flag *values*, so
    sumsoftflags == soft count but sumhardflags == 2 x hard count.

    QCF::

        0: no flags
        1: 1-3 soft flags, no hard flags
        2: >3 soft flags OR >=1 hard flag OR rejected by day/night logic
           (code tests sumhardflags >= 2, i.e. 2 x count, so one hard flag suffices)

    Rows that are not records: where a missing-values flag (``MissingValues``,
    ``FLAG_*_MISSING_TEST``) is NaN and the target value is NaN, the row is an
    empty slot rather than a record (mixed-resolution meteo screening puts
    coarse records on a finer grid). A measured value is always a record. Such rows get QCF and flag sums NaN and are left out of every count
    in the reports. Without such NaN nothing changes.

    Data Access:
        - flagqcf: Overall QCF flag for each record
        - filteredseries: Data with QCF=2 records set to NaN (general use)
        - filteredseries_hq: Only QCF=0 records (strict quality)
        - flags: Full DataFrame with all individual flags, flag sums, and QCF results
    """

    def __init__(self,
                 df: DataFrame,
                 target_col: str,
                 outname: str = None,
                 swinpot_col: str = None,
                 idstr: str = None,
                 nighttime_threshold: float = 20,
                 ustar_scenarios: list = None,
                 night_col: str = None,
                 ):
        """Initialize QCF calculator.

        Args:
            df: DataFrame containing individual test flag columns (e.g.
                FLAG_TEST1_L41_NEE_TEST). Values must be 0/1/2. Every column that
                starts with ``FLAG_``, ends with ``_TEST`` or ``_QCF`` and contains the target
                name (for fluxes also related names, e.g. FC for NEE; see
                ``identify_flagcols``) is used, whatever its idstr.
            target_col: Column name of the target variable to calculate QCF for (e.g., 'NEE' or 'FC').
                This name must appear in flag column names for proper identification.
            outname: Output name for QCF flag columns. If None, uses target_col name.
            idstr: ID string for the output column names, e.g. '_L41' gives
                FLAG_L41_NEE_QCF. It does not select the flag columns. With
                ``ustar_scenarios`` it also names the current USTAR scenario.
                If None, the output names carry no ID string.
            swinpot_col: Column name of solar potential radiation for daytime/nighttime
                separation. If provided, enables separate acceptance thresholds for day/night.
            nighttime_threshold: Solar radiation threshold (W/m²) below which records
                are considered nighttime. Default 20 W/m².
            night_col: Column name of a day/night flag (1 night, 0 day), e.g. the ``NIGHTTIME``
                column of the flux post-processing chain. It replaces ``swinpot_col`` and
                ``nighttime_threshold`` for the day/night separation, so the QCF uses the
                same night as the other steps. Give either ``swinpot_col`` or ``night_col``.
            ustar_scenarios: List of USTAR filtering scenario names (e.g., ['CUT_50', 'CUT_75']).
                If provided, automatically excludes irrelevant USTAR flags for current scenario.

        Raises:
            ValueError: If ``ustar_scenarios`` is given and idstr does not name
                exactly one of them.
            ValueError: If both ``swinpot_col`` and ``night_col`` are given.
            KeyError: If target_col, swinpot_col or night_col column not found in DataFrame.

        Example:
            >>> import diive as dv, pandas as pd
            >>> df = pd.DataFrame({'NEE': [1.0, 2.0], 'FLAG_TEST1_L41_NEE_TEST': [0, 2]},
            ...                   index=pd.date_range('2024-06-01', periods=2, freq='30min'))
            >>> qcf = dv.qaqc.FlagQCF(df=df, target_col='NEE', idstr='_L41')
        """
        if target_col not in df.columns:
            raise KeyError(f"Column '{target_col}' not found in DataFrame")
        if swinpot_col and swinpot_col not in df.columns:
            raise KeyError(f"Column '{swinpot_col}' not found in DataFrame")
        if night_col and night_col not in df.columns:
            raise KeyError(f"Column '{night_col}' not found in DataFrame")
        if swinpot_col and night_col:
            raise ValueError("Give either swinpot_col or night_col for the day/night "
                             "separation, not both.")

        self.df = df.copy()  # Original data
        self.series = df[target_col].copy()
        self.series_name = target_col
        self.swinpot_data = df[swinpot_col].copy() if swinpot_col else None
        self.ustar_scenarios = ustar_scenarios  # Required to get the correct USTAR FLAG_ columns for each scenario

        self.outname = outname if outname else target_col

        self.idstr = validate_id_string(idstr=idstr)

        # Identify FLAG columns. With USTAR scenarios, the flag columns of the
        # other scenarios are left out.
        exclude_ustar_ids = self._other_ustar_scenarios(self.idstr, ustar_scenarios)
        flagcols = identify_flagcols(df=df, seriescol=target_col, exclude_ustar_ids=exclude_ustar_ids)
        self._flags_df = df[flagcols].copy()

        # MissingValues flags every row 0 or 2, so a NaN there together with a
        # missing value marks a row that was never a record (an empty slot between
        # coarse records on a finer grid). Such rows must not be counted or rated
        # as good. A measured value is always a record, whatever its missing flag,
        # so its hard flags still apply.
        missingcols = [c for c in flagcols if str(c).endswith(f"_{MissingValues.flagid}_TEST")]
        if missingcols:
            self._is_record = df[missingcols].notna().any(axis=1) | df[target_col].notna()
        else:
            self._is_record = pd.Series(True, index=df.index)

        # Detect daytime and nighttime
        if night_col:
            # float with NaN kept, as the flags from potential radiation
            self.nighttime = df[night_col].astype(float).rename('NIGHTTIME')
            self.daytime = (1 - self.nighttime).rename('DAYTIME')
        elif self.swinpot_data is not None:
            self.daytime, self.nighttime = \
                daytime_nighttime_flag_from_swinpot(swinpot=self.swinpot_data, nighttime_threshold=nighttime_threshold)
        else:
            self.daytime = None
            self.nighttime = None

        # Generate QCF column names
        self.filteredseriescol = f"{self.outname}{self.idstr}_QCF"  # Quality-controlled flux
        self.filteredseriescol_hq = f"{self.outname}{self.idstr}_QCF0"  # Quality-controlled flux, highest quality
        self.flagqcfcol = f"FLAG{self.idstr}_{self.outname}_QCF"  # Overall flag
        self.sumflagscol = f'SUM{self.idstr}_{self.outname}_FLAGS'
        self.sumhardflagscol = f'SUM{self.idstr}_{self.outname}_HARDFLAGS'
        self.sumsoftflagscol = f'SUM{self.idstr}_{self.outname}_SOFTFLAGS'

        self.daytime_accept_qcf_below = None
        self.nighttime_accept_qcf_below = None

    @staticmethod
    def _other_ustar_scenarios(idstr: str, ustar_scenarios: list | None) -> list | None:
        """The USTAR scenarios whose flags are left out: all but the one named in *idstr*."""
        if not ustar_scenarios:
            return None
        # Match whole '_label_' tokens: 'CUT_16' is not the scenario of '_L3.3_CUT_1625'.
        current = [u for u in ustar_scenarios if f"_{u}_" in f"_{idstr}_"]
        if len(current) != 1:
            found = "No" if not current else "More than one"
            raise ValueError(f"(!){found} USTAR scenario detected in idstr={idstr!r}: "
                             f"ustar_scenarios={ustar_scenarios}, "
                             f"matched={current}. "
                             f"idstr must contain exactly one scenario name.")
        others = list(ustar_scenarios)
        others.remove(current[0])
        return others

    @classmethod
    def input_columns(cls,
                      df: DataFrame,
                      target_col: str,
                      swinpot_col: str = None,
                      idstr: str = None,
                      ustar_scenarios: list = None,
                      night_col: str = None) -> list:
        """The columns of *df* that FlagQCF reads, in the order of *df*.

        These are the target, the potential radiation or day/night flag and the test flags that
        would be used. ``FlagQCF(df=df[FlagQCF.input_columns(df, ...)], ...)``
        gives the same flags and results as the full frame, while the instance
        keeps a copy of these columns only. ``get()`` then returns these columns
        plus the results.

        Args:
            df: Frame the flags would be taken from.
            target_col, swinpot_col, idstr, ustar_scenarios, night_col: As for ``FlagQCF``.

        Returns:
            Column names, a subset of ``df.columns``.
        """
        exclude = cls._other_ustar_scenarios(validate_id_string(idstr=idstr), ustar_scenarios)
        wanted = set(identify_flagcols(df=df, seriescol=target_col, exclude_ustar_ids=exclude))
        wanted.add(target_col)
        if swinpot_col:
            wanted.add(swinpot_col)
        if night_col:
            wanted.add(night_col)
        return [c for c in df.columns if c in wanted]

    @property
    def flags(self) -> DataFrame:
        r"""Return dataframe containing all test flags and calculated QCF results.

        Returns:
            DataFrame with original test flags plus calculated QCF columns:
                - FLAG*_QCF: Overall quality flag (0/1/2)
                - SUM*_FLAGS: Sum of all flag values (soft sum + hard sum)
                - SUM*_HARDFLAGS: Sum of hard-flag values (2 x hard-flag count)
                - SUM*_SOFTFLAGS: Sum of soft-flag values (== soft-flag count)
                - \*_QCF: Quality-controlled series (NaN for QCF=2)
                - \*_QCF0: Highest-quality series (NaN for QCF>0)
        """
        if not isinstance(self._flags_df, DataFrame):
            raise Exception('Results for flags are empty')
        return self._flags_df

    @property
    def filteredseries(self) -> Series:
        """Return quality-controlled series with rejected records as NaN.

        Records with QCF=2 (poor quality) are set to NaN. Use this for general
        analysis where marginal data (QCF=1) is acceptable.

        Returns:
            Series with original values where QCF<2, NaN elsewhere.
        """
        return self.flags[self.filteredseriescol]

    @property
    def filteredseries_hq(self) -> Series:
        """Return highest-quality series with only QCF=0 records.

        Records with QCF>0 (any flags) are set to NaN. Use this for stringent
        analysis requiring only the best-quality data.

        Returns:
            Series with original values where QCF=0, NaN elsewhere.
        """
        return self.flags[self.filteredseriescol_hq]

    @property
    def flagqcf(self) -> Series:
        """Return overall QCF flag for each record.

        QCF values:
            0 = Good quality (all flags pass)
            1 = Marginal quality (minor issues, 1-3 soft flags)
            2 = Poor quality (critical issues or too many soft flags)

        Returns:
            Series with QCF values (0, 1 or 2). A record for which no test raised a
            flag - including one where every test flag is NaN - has flag sums of zero
            and therefore QCF=0. NaN only for rows that are not records (missing-values
            flag and value NaN, see the class docstring).
        """
        return self.flags[self.flagqcfcol]

    def get(self) -> DataFrame:
        """Return original DataFrame with calculated QCF results appended.

        Combines the original input data with all new QCF-related columns:
        QCF flag, flag sums, and quality-controlled series variants.

        Returns:
            DataFrame with original columns plus new QCF columns.
        """
        returndf = self.df.copy()  # Main data
        newcols = [col for col in self.flags.columns if col not in returndf]
        newcolsdf = self.flags[newcols].copy()
        returndf = pd.concat([returndf, newcolsdf], axis=1)  # Add new columns to main data
        [detail(f"Added column {c}.") for c in newcols]
        return returndf

    def calculate(self,
                  daytime_accept_qcf_below: int = 2,
                  nighttime_accept_qcf_below: int = 2):
        """Calculate QCF from test flags and generate quality-controlled series.

        Orchestrates the complete QCF workflow:
        1. Sum hard (value 2) and soft (value 1) flags
        2. Apply QCF decision logic
        3. Apply daytime/nighttime-specific thresholds if swinpot was provided
        4. Generate filtered series with rejected values as NaN

        Args:
            daytime_accept_qcf_below: Accept daytime records where QCF < this value.
                Default 2 (rejects only QCF=2). Set to 1 to also reject QCF=1.
            nighttime_accept_qcf_below: Accept nighttime records where QCF < this value.
                Default 2. Separate threshold useful for day/night quality differences.

        Note:
            Only applies daytime/nighttime logic if swinpot was provided at init.
            Otherwise, all records with QCF>=2 are rejected uniformly.
        """
        self.daytime_accept_qcf_below = daytime_accept_qcf_below
        self.nighttime_accept_qcf_below = nighttime_accept_qcf_below
        self._flags_df = self._calculate_flagsums(df=self._flags_df)
        self._flags_df = self._calculate_flag_qcf(df=self._flags_df)
        # Guarded: pandas upcasts on an assignment even when the mask selects nothing.
        if not self._is_record.all():
            self._flags_df.loc[~self._is_record, [self.flagqcfcol, self.sumflagscol,
                                                  self.sumhardflagscol, self.sumsoftflagscol]] = np.nan
        self._add_series()
        self._calculate_series_qcf()

    def _add_series(self):
        """Add original series to flags dataframe for QC processing."""
        self._flags_df[self.series_name] = self.series.copy()

    def _calculate_series_qcf(self):
        """Generate quality-controlled series variants (QCF and QCF0)."""
        # Accepted-quality fluxes
        self._flags_df[self.filteredseriescol] = self._flags_df[self.series_name].copy()
        ix = self._flags_df[self.flagqcfcol] == 2
        self._flags_df.loc[ix, self.filteredseriescol] = np.nan

        # Highest-quality fluxes
        self._flags_df[self.filteredseriescol_hq] = self._flags_df[self.series_name].copy()
        ix = self._flags_df[self.flagqcfcol] > 0
        self._flags_df.loc[ix, self.filteredseriescol_hq] = np.nan

    def _test_flagcols(self) -> list:
        """Names of the individual test flags (FLAG_*_TEST) in ``flags``, in chain order."""
        return [c for c in identify_flagcols(df=self.flags, seriescol=self.series_name)
                if str(c).startswith('FLAG_') and str(c).endswith('_TEST')]

    def _measured_flags(self, test_cols: list) -> DataFrame:
        """Flags *test_cols* of the measured records (a record with a target value)."""
        ix_measured = self.df[self.series_name].notna() & self._is_record
        return self.flags[test_cols][ix_measured].copy()

    def _progressive_qcf(self, flags: DataFrame, test_cols: list) -> list:
        """QCF after each test, with all tests up to it applied, one Series per test.

        The day/night accept thresholds apply as in the final QCF.
        """
        qcf = []
        for k in range(1, len(test_cols) + 1):
            prog = flags[test_cols[:k]].copy()
            prog = self._calculate_flagsums(df=prog)
            prog = self._calculate_flag_qcf(df=prog)
            qcf.append(prog[self.flagqcfcol])
        return qcf

    def _record_periods(self, records: DataFrame) -> list:
        """(label, rows) of *records* for all records, then daytime and nighttime if known."""
        periods = [("all", records)]
        if isinstance(self.daytime, Series):
            periods.append(("day", records.loc[self.daytime.reindex(records.index) == 1]))
        if isinstance(self.nighttime, Series):
            periods.append(("night", records.loc[self.nighttime.reindex(records.index) == 1]))
        return periods

    def _accept_rule(self) -> str:
        """Which QCF values are accepted, at daytime and nighttime if they differ."""
        def accepted(below):
            return "QCF 0 and 1" if below is None or below >= 2 else "QCF 0" if below == 1 else "none"
        if self.daytime is None and self.nighttime is None:
            return accepted(2)
        day, night = accepted(self.daytime_accept_qcf_below), accepted(self.nighttime_accept_qcf_below)
        return f"{day}, day and night" if day == night else f"daytime {day}, nighttime {night}"

    def _missing_test_cols(self, test_cols: list) -> list:
        """The missing-values tests among *test_cols* (``MissingValues``)."""
        return [c for c in test_cols if str(c).endswith(f"_{MissingValues.flagid}_TEST")]

    def report_qcf_flags(self):
        """Print how many measured records each test passed, warned and failed.

        One table with a block per test (in chain order): all records, then
        daytime and nighttime if potential radiation was given. Counts are
        measured records (a value exists). *Not tested* counts measured records
        without a flag from that test, e.g. records a rolling test could not
        reach. The missing-values test flags only missing records, so it is
        listed above the table instead.
        """
        test_cols = self._test_flagcols()
        records = self.flags[self._is_record]
        measured = records[records[self.series_name].notna()]
        missing_cols = self._missing_test_cols(test_cols)
        tests = [c for c in test_cols if c not in missing_cols]

        lines = [f"Measured records: {_fmt_n(len(measured))} of {_fmt_n(len(records))}"]
        if missing_cols:
            n_missing = len(records) - len(measured)
            lines.append(f"Missing records: {_fmt_n(n_missing)} "
                         f"({_fmt_pct(n_missing, len(records))} %), flagged by the missing-values test")
        if not tests:
            _print_report(f"Test flags: {self.series_name}", lines + ["No outlier tests applied."])
            return

        periods = self._record_periods(measured)
        split = len(periods) > 1  # day and night known
        table = _report_table()
        table.add_column("Test", overflow="fold")
        if split:
            table.add_column("Period", no_wrap=True)
        for name in ("Tested", "Pass\n(0)", "Warn\n(1)", "Fail\n(2)", "Fail\n%", "Not\ntested"):
            table.add_column(name, justify="right", no_wrap=True)
        for col in tests:
            label = _test_label(col, self.series_name)
            shown = [(name, rows) for name, rows in periods if name == "all" or len(rows)]
            for k, (name, rows) in enumerate(shown):
                flag = rows[col]
                n_tested = int(flag.notna().sum())
                n_fail = int((flag == 2).sum())
                cells = [_fmt_n(n_tested), _fmt_n(int((flag == 0).sum())), _fmt_n(int((flag == 1).sum())),
                         _fmt_n(n_fail), _fmt_pct(n_fail, n_tested), _fmt_n(len(flag) - n_tested)]
                table.add_row(label if k == 0 else "", *([name] if split else []), *cells,
                              end_section=split and k == len(shown) - 1)
        _print_report(f"Test flags: {self.series_name}", lines, table)

    def report_qcf_evolution(self):
        """Print how the QCF changes as the tests are applied one after the other.

        One row per test in chain order, each with all tests up to it applied
        and the day/night accept rule of the final QCF: the records the test
        itself failed (2) and warned (1), the records it newly rejected
        (failed records already rejected by an earlier test are not new), and
        the QCF distribution after it. Counts are measured records. The
        missing-values test is left out, it flags only missing records.
        """
        test_cols = self._test_flagcols()
        flags = self._measured_flags(test_cols)
        n_measured = len(flags)
        tests = [c for c in test_cols if c not in self._missing_test_cols(test_cols)]
        lines = [f"Measured records: {_fmt_n(n_measured)}",
                 f"Accepted: {self._accept_rule()}",
                 "Each row applies all tests up to it."]
        day_night = self.daytime is not None or self.nighttime is not None
        if day_night and min(self.daytime_accept_qcf_below, self.nighttime_accept_qcf_below) < 2:
            lines.append("Newly rejected includes soft flags where only QCF 0 is accepted.")
        if not tests:
            _print_report(f"QCF evolution: {self.series_name}", lines[:1] + ["No outlier tests applied."])
            return

        table = _report_table()
        table.add_column("#", justify="right", no_wrap=True)
        table.add_column("Test", overflow="fold")
        for name in ("Fail\n(2)", "Warn\n(1)", "Newly\nrejected", "QCF 0", "QCF 1", "QCF 2", "Rejected\n%"):
            table.add_column(name, justify="right", no_wrap=True)
        n_rejected_before = 0
        for k, (col, qcf) in enumerate(zip(tests, self._progressive_qcf(flags, tests), strict=True), 1):
            n0, n1, n2 = (int((qcf == v).sum()) for v in (0, 1, 2))
            table.add_row(str(k), _test_label(col, self.series_name),
                          _fmt_n(int((flags[col] == 2).sum())), _fmt_n(int((flags[col] == 1).sum())),
                          _fmt_n(n2 - n_rejected_before), _fmt_n(n0), _fmt_n(n1), _fmt_n(n2),
                          _fmt_pct(n2, n_measured))
            n_rejected_before = n2
        _print_report(f"QCF evolution: {self.series_name}", lines, table)

    def report_qcf_series(self):
        """Print the summary of the QCF: period, records, QCF distribution and accepted records.

        Records are the expected records (measured or missing) of the period.
        The QCF counts are measured records. Accepted records (QCF below the
        accept threshold) make up the quality-controlled series. With potential
        radiation, daytime and nighttime counts are shown too.
        """
        records = self.flags[self._is_record]
        values = records[self.series_name]
        qcf = records[self.flagqcfcol]
        measured = values.notna()
        accepted = records[self.filteredseriescol].notna()
        n_records, n_measured = len(records), int(measured.sum())

        lines = []
        if n_records:
            ix = records.index
            seconds = (ix.second != 0).any() or (ix.microsecond != 0).any()
            stamp = '%Y-%m-%d %H:%M:%S' if seconds else '%Y-%m-%d %H:%M'
            name = f" ({ix.name})" if ix.name else ""
            lines.append(f"Period: {ix[0].strftime(stamp)} to {ix[-1].strftime(stamp)}{name}, "
                         f"{_fmt_duration(ix)}")
            lines.append(f"Time resolution: {describe_time_resolution(ix)}")
        lines.append(f"Accepted: {self._accept_rule()} (the quality-controlled series)")
        lines.append("QCF counts are measured records. All records include the missing ones.")

        periods = self._record_periods(records)
        table = _report_table()
        table.add_column("", overflow="fold")
        for name in ["Records", "% of all", "% measured"] + [name.capitalize() for name, _ in periods[1:]]:
            table.add_column(name, justify="right", no_wrap=True)

        def row(label, mask, of_records=True, of_measured=True, end_section=False):
            n = int(mask.sum())
            by_period = [_fmt_n(int(mask.reindex(rows.index).sum())) for _, rows in periods[1:]]
            table.add_row(label, _fmt_n(n), _fmt_pct(n, n_records) if of_records else "",
                          _fmt_pct(n, n_measured) if of_measured else "", *by_period,
                          end_section=end_section)

        everything = pd.Series(True, index=records.index)
        row("All records", everything, of_measured=False)
        row("Missing", ~measured, of_measured=False)
        row("Measured", measured, end_section=True)
        row("QCF 0, no flag", measured & (qcf == 0), of_records=False)
        row("QCF 1, soft flags only", measured & (qcf == 1), of_records=False)
        row("QCF 2, rejected", measured & (qcf == 2), of_records=False, end_section=True)
        row("Accepted", accepted)
        _print_report(f"QCF summary: {self.series_name}", lines, table)

    def screening_report(self) -> tuple[DataFrame, str]:
        """Build a per-step data-availability report as a table + formatted text.

        For each individual test (applied cumulatively, in chain order) and for
        each period (OVERALL, plus DAYTIME / NIGHTTIME when ``swinpot`` was given
        at init), counts the records that are potential, measured, retained
        (QCF < 2) and rejected (QCF == 2), with percentages. Built for
        publication-ready screening statistics.

        Returns:
            (table, text):
              - table: tidy DataFrame, one row per (period, step), columns
                ``period, step, test, n_potential, n_measured, n_new_rejected,
                n_retained, n_rejected, perc_retained, perc_rejected``.
              - text: the same numbers formatted as fixed-width tables (one
                section per period), ready to drop into a report.
        """
        test_cols = self._test_flagcols()

        periods = [("OVERALL", self._is_record)]
        if isinstance(self.daytime, Series):
            periods.append(("DAYTIME", (self.daytime == 1) & self._is_record))
        if isinstance(self.nighttime, Series):
            periods.append(("NIGHTTIME", (self.nighttime == 1) & self._is_record))

        prog_qcf = self._progressive_qcf(self._measured_flags(test_cols), test_cols)

        rows = []
        for period_name, mask in periods:
            period_ix = mask[mask].index
            n_potential = len(period_ix)
            prev_rej = 0
            for k, test_col in enumerate(test_cols):
                q = prog_qcf[k]
                q = q.loc[q.index.intersection(period_ix)]
                n_measured = len(q)
                n_rejected = int((q == 2).sum())
                n_retained = int((q < 2).sum())
                n_new_rejected = n_rejected - prev_rej
                prev_rej = n_rejected
                perc_ret = (n_retained / n_measured * 100) if n_measured else 0.0
                perc_rej = (n_rejected / n_measured * 100) if n_measured else 0.0
                test_name = str(test_col).replace('FLAG_', '').replace('_TEST', '')
                # Drop the redundant variable prefix so the method shows (e.g.
                # "observed_value_OUTLIER_HAMPEL" -> "OUTLIER_HAMPEL").
                if test_name.startswith(self.series_name + '_'):
                    test_name = test_name[len(self.series_name) + 1:]
                rows.append(dict(
                    period=period_name, step=k + 1, test=test_name,
                    n_potential=n_potential, n_measured=n_measured,
                    n_new_rejected=n_new_rejected, n_retained=n_retained,
                    n_rejected=n_rejected, perc_retained=perc_ret,
                    perc_rejected=perc_rej))

        table = DataFrame(rows, columns=[
            'period', 'step', 'test', 'n_potential', 'n_measured',
            'n_new_rejected', 'n_retained', 'n_rejected', 'perc_retained',
            'perc_rejected'])
        text = self._format_screening_text(table, periods)
        return table, text

    def _format_screening_text(self, table: DataFrame, periods: list) -> str:
        """Render :meth:`screening_report`'s table as fixed-width text sections."""
        lines = ["=" * 92,
                 f"STEPWISE SCREENING REPORT: {self.series_name}",
                 "=" * 92,
                 "Records retained where QCF < 2 (good/marginal), rejected where QCF == 2.",
                 ""]
        if table.empty:
            lines.append("No outlier tests applied yet.")
            return "\n".join(lines) + "\n"
        for period_name, _ in periods:
            sub = table[table['period'] == period_name]
            if sub.empty:
                continue
            n_potential = int(sub['n_potential'].iloc[0])
            n_measured = int(sub['n_measured'].iloc[0])
            perc_meas = (n_measured / n_potential * 100) if n_potential else 0.0
            # Final retained/rejected = last step (cumulative through all tests).
            final = sub.iloc[-1]
            lines.append(f"--- {period_name} ---")
            lines.append(f"   Potential records : {n_potential:>7}")
            lines.append(f"   Measured records  : {n_measured:>7}  "
                         f"({perc_meas:5.1f}% of potential)")
            lines.append(f"   Retained (QCF<2)  : {int(final['n_retained']):>7}  "
                         f"({final['perc_retained']:5.1f}% of measured)")
            lines.append(f"   Rejected (QCF=2)  : {int(final['n_rejected']):>7}  "
                         f"({final['perc_rejected']:5.1f}% of measured)")
            lines.append("")
            header = (f"   {'Step':<4} {'Test':<26} {'New rej':>8} "
                      f"{'Retained':>9} {'Rejected':>9} {'Ret %':>7} {'Rej %':>7}")
            lines.append(header)
            lines.append("   " + "-" * (len(header) - 3))
            for _, r in sub.iterrows():
                # Keep the tail (method name) if a name is still too long.
                test = r['test'] if len(r['test']) <= 26 else "..." + r['test'][-23:]
                lines.append(
                    f"   {int(r['step']):<4} {test:<26} {int(r['n_new_rejected']):>8} "
                    f"{int(r['n_retained']):>9} {int(r['n_rejected']):>9} "
                    f"{r['perc_retained']:>7.1f} {r['perc_rejected']:>7.1f}")
            lines.append("")
        lines.append("=" * 92)
        return "\n".join(lines) + "\n"

    def _calculate_flag_qcf(self, df: DataFrame) -> DataFrame:
        """Calculate QCF flag (0/1/2) using hierarchical decision rules and apply day/night thresholds."""

        # Initialize the column; every record is assigned below, since the flag sums are
        # zero (not NaN) where no flag was raised, which the next rule turns into QCF=0.
        df[self.flagqcfcol] = np.nan

        # QCF is 0 if all flags show zero
        ix = df[self.sumflagscol] == 0
        df.loc[ix, self.flagqcfcol] = 0

        # QCF is 2 if more than three soft flags were raised
        ix = df[self.sumsoftflagscol] > 3
        df.loc[ix, self.flagqcfcol] = 2

        # QCF is 2 if at least one hard flag was raised
        ix = df[self.sumhardflagscol] >= 2
        df.loc[ix, self.flagqcfcol] = 2

        # QCF is 1 if no hard flag and max. three soft flags and
        # min. one soft flag were raised
        ix = (df[self.sumsoftflagscol] <= 3) & (df[self.sumsoftflagscol] >= 1) & (df[self.sumhardflagscol] == 0)
        df.loc[ix, self.flagqcfcol] = 1

        # Flag daytime values based on param. Reindexed first: report_qcf_evolution
        # passes a subset of records, and letting `&` align a subset index against
        # the full one clears the index freq of every frame sharing that index
        # (pandas 3), which breaks later resampling.
        if isinstance(self.daytime, Series):
            ix = (df[self.flagqcfcol] >= self.daytime_accept_qcf_below) & (self.daytime.reindex(df.index) == 1)
            df.loc[ix, self.flagqcfcol] = 2

        # Flag nighttime values based on param
        if isinstance(self.nighttime, Series):
            ix = (df[self.flagqcfcol] >= self.nighttime_accept_qcf_below) & (self.nighttime.reindex(df.index) == 1)
            df.loc[ix, self.flagqcfcol] = 2

        # Daytime and nighttime flags are only calculated when swinpot is provided.
        # This means that if both do not exist, no separation into daytime and nighttime
        # was done. In that case, all records where QCF = 2 are rejected.
        if not isinstance(self.daytime, Series) and not isinstance(self.nighttime, Series):
            default_accept_qcf_below = 2
            ix = (df[self.flagqcfcol] >= default_accept_qcf_below)
            df.loc[ix, self.flagqcfcol] = 2

        return df

    def _calculate_flagsums(self, df: DataFrame) -> DataFrame:
        """Sum hard flags (value 2) and soft flags (value 1) across all FLAG_*_TEST columns."""

        # Get variables that contain flag data (individual quality test results)
        onlyflagtests = [c for c in df.columns if str(c).startswith('FLAG_') and str(c).endswith('_TEST')]
        onlyflagtests_df = df[onlyflagtests]

        # Build flag sums from flag data
        sumhardflags = sum_flag_value(onlyflagtests_df, 2)  # The sum of all flags that show 2
        sumsoftflags = sum_flag_value(onlyflagtests_df, 1)  # The sum of all flags that show 1
        sumflags = sumhardflags.add(sumsoftflags)  # Sum of all flags

        # Add flag sums to overall flag dataframe
        df[self.sumhardflagscol] = sumhardflags
        df[self.sumsoftflagscol] = sumsoftflags
        df[self.sumflagscol] = sumflags
        return df

    def showplot_qcf_heatmaps(self, maxabsval: float = None, figsize: tuple = (18, 8),
                              flags: DataFrame = None):
        """Display 4-panel heatmap showing data before/after QC and flag distribution.

        Panels (left to right):
        1. Original series (before QC)
        2. Quality-controlled series (after QC, NaN where QCF=2)
        3. Flag sums (sum of the flag values of all tests)
        4. QCF overall flag (0=good, 1=marginal, 2=poor)

        Uses datetime heatmap layout (e.g., day-of-year vs hour-of-day) for visual patterns.

        Args:
            maxabsval: Max absolute value for colorbar symmetry. If None, auto-scales.
                Useful for comparing multiple panels with same scale.
            figsize: Figure dimensions (width, height) in inches. Default (18, 8).
            flags: Frame to draw instead of ``flags``, with the same index and
                columns, e.g. a copy prepared for display. Default ``flags``.
        """
        from matplotlib.colors import ListedColormap
        import diive.core.plotting.styles.chainplots as cp

        flags = self.flags if flags is None else flags
        fig = plt.figure(facecolor='white', figsize=figsize, layout='constrained')
        gs = fig.add_gridspec(1, 4)
        ax_before = fig.add_subplot(gs[0, 0])
        ax_after = fig.add_subplot(gs[0, 1], sharey=ax_before)
        ax_flagsum = fig.add_subplot(gs[0, 2], sharey=ax_before)
        ax_flag = fig.add_subplot(gs[0, 3], sharey=ax_before)

        # The flux crosses zero, so its two panels share one colour scale centred on zero.
        # Without a given limit the 99th percentile of |values| sets it: one extreme
        # half-hour would otherwise flatten everything else.
        limit = maxabsval or cp.symmetric_limit(flags[self.series_name])
        vmin, vmax = (-limit, limit) if limit else (None, None)
        common = dict(color_bad=cp.NAN_COLOR, cb_labelsize=8)
        HeatmapDateTime(series=flags[self.series_name]).plot(
            ax=ax_before, vmin=vmin, vmax=vmax, cmap=cp.HEATMAP_CMAP, cb_extend='both',
            cb_digits_after_comma='auto', format_style=cp.heatmap_style("Before the tests"), **common)
        HeatmapDateTime(series=flags[self.filteredseriescol]).plot(
            ax=ax_after, vmin=vmin, vmax=vmax, cmap=cp.HEATMAP_CMAP, cb_extend='both',
            cb_digits_after_comma='auto', format_style=cp.heatmap_style("After the tests"), **common)
        HeatmapDateTime(series=flags[self.sumflagscol]).plot(
            ax=ax_flagsum, cmap='YlOrRd', cb_digits_after_comma=0,
            format_style=cp.heatmap_style("Sum of the test flags"), **common)
        cp.integer_colorbar(fig.axes[-1])
        HeatmapDateTime(series=flags[self.flagqcfcol]).plot(
            ax=ax_flag, vmin=-0.5, vmax=2.5, cmap=ListedColormap(cp.QCF_COLORS),
            cb_digits_after_comma=0, format_style=cp.heatmap_style("Overall flag (QCF)"), **common)
        cp.integer_colorbar(fig.axes[-1], labels={0: '0 passed', 1: '1 warning', 2: '2 rejected'})
        for ax in (ax_after, ax_flagsum, ax_flag):
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.yaxis.get_label().set_visible(False)

        qcf = flags[self.flagqcfcol]
        n = int(qcf.notna().sum())
        counts = {code: int((qcf == code).sum()) for code in (0, 1, 2)}
        pct = {code: f"{100 * c / n:.1f} %" if n else "-" for code, c in counts.items()}
        cp.figure_title(
            fig, f"Quality flags: {self.series_name}",
            f"QCF 0 (passed): {counts[0]:,} ({pct[0]})   QCF 1 (warning): {counts[1]:,} ({pct[1]})   "
            f"QCF 2 (rejected): {counts[2]:,} ({pct[2]})   grey: no record")
        fig.show()

    def showplot_qcf_timeseries(self, figsize=(16, 20), flags: DataFrame = None):
        """Display all QCF data columns as individual time series subplots.

        Creates subplots for: original series, test flags, flag sums, and QCF flag.
        Useful for detailed inspection of temporal patterns and data quality.

        Args:
            figsize: Figure dimensions (width, height) in inches. Default (16, 20).
            flags: Frame to draw instead of ``flags``, e.g. a copy prepared for
                display. Default ``flags``.
        """
        flags = self.flags if flags is None else flags
        flags.plot(subplots=True, figsize=figsize)
        plt.show()
