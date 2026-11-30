"""
Z-SCORE INCREMENTS: ABRUPT CHANGE DETECTION
=============================================

Detect outliers based on z-scores of consecutive value changes (forward, backward, combined).
The method calculates z-scores for the three types of increments and flags values
where all three exceed the threshold. A record at the edge of a gap-free run is
compared with the next two records of its run instead.

Quality flags:
  - flag=0: Value within acceptable range (valid)
  - flag=2: Value detected as outlier (removed)
  - NaN: Record missing in the input, so no test could be performed

See examples/preprocessing/outlier_detection/outlier_incremental.py for working examples.

Part of the diive library: https://github.com/holukas/diive
"""
import numpy as np
from pandas import Series, DatetimeIndex

from diive.core.dfun.stats import double_diff_absolute
from diive.core.base.flagbase import FlagBase
from diive.core.utils.console import detail, warn
from diive.preprocessing.outlier_detection.zscore import zScore


class zScoreIncrements(FlagBase):
    """Identify outliers based on z-score of record increments.

    The algorithm detects outliers by analyzing abrupt changes between consecutive values.
    Three types of increments are calculated for each record:

    1. **Forward increment:** absolute difference from previous value
    2. **Backward increment:** absolute difference to next value
    3. **Combined increment:** sum of forward and backward increments

    Z-scores are calculated for each increment type, and values are flagged as outliers
    only when ALL THREE increments exceed the z-score threshold. An isolated spike has
    large increments on both sides and is flagged. A step change or a gradual change
    does not have both and is kept.

    A record at the start or end of a gap-free run (after a gap, at a series end, or
    next to a record removed by an earlier iteration) has a neighbour on one side
    only. It is compared with the next two records of its run, ``x1`` and ``x2``
    (as in the ``Hampel`` filter with ``use_differencing=True``), and flagged only
    when all four tests exceed the threshold:

    1. the one available increment, ``|x - x1|``;
    2. in place of the missing increment, the distance to the linear
       extrapolation from the run, ``|x - (2 x1 - x2)|``;
    3. the sum of 1 and 2;
    4. the distance to the second record, ``|x - x2|``.

    The z-scores use the same means and standard deviations as the tests of the
    inner records, so within one iteration the inner records get the same flags as
    without the edge test. Test 2 keeps a record at the start of a steady rise or
    fall. Test 4 keeps a clean record whose neighbour is the spike: there ``x`` is
    close to ``x2``, while tests 1 to 3 see the spike at ``x1``. A large step right
    at the edge of a run looks like a spike from one side, so the edge record is
    then also flagged. Records in runs of one or two have no such test. They keep
    flag 0, and with ``verbose=True`` a warning gives their number.

    Example:
        >>> import diive as dv
        >>> s = dv.load_exampledata_parquet()['NEE_CUT_REF_orig'].loc['2022-07']
        >>> zi = dv.outliers.zScoreIncrements(series=s, thres_zscore=4).run()
        >>> cleaned = zi.filteredseries

        See `examples/preprocessing/outlier_detection/outlier_incremental.py` for complete examples.
    """

    flagid = 'OUTLIER_INCRZ'
    uses_neighbours = True

    def __init__(self,
                 series: Series,
                 idstr: str = None,
                 thres_zscore: float = 4,
                 showplot: bool = False,
                 verbose: bool = False):
        """Initialize z-score increments outlier detection.

        Args:
            series: Time series in which outliers are identified.
            idstr: Identifier, added as suffix to output variable names.
            thres_zscore: Threshold for z-score. Scores above this value are flagged.
                Z-scores are calculated from increments between consecutive records.
                Default 4 is conservative; lower values detect more outliers.
            showplot: If True, displays visualization of detected outliers.
            verbose: If True, prints iteration statistics to console.
        """
        super().__init__(series=series, flagid=self.flagid, idstr=idstr)
        self.verbose = False
        self.thres_zscore = thres_zscore
        self.showplot = showplot
        self.verbose = verbose

        # Detection works on the z-scores of three increment series, not on the
        # values directly, so there is no single data-unit band to overlay.
        self.last_upper_bound = None
        self.last_lower_bound = None

        # Records in runs of one or two, which no iteration could test. They keep
        # flag 0, so the count is reported after calc() (as Hampel does, L423).
        self._untested = None

    def calc(self, repeat: bool = True, progress_callback=None):
        """Calculate overall flag, based on individual flags from multiple iterations.

        Args:
            repeat: If *True*, the outlier detection is repeated until all
                outliers are removed.
            progress_callback: Optional ``callable(iteration, n_outliers,
                filteredseries)`` invoked after each iteration (e.g. to drive a
                progress bar / live-update the cleaned series).

        """

        self._overall_flag, n_iterations = self.repeat(
            self.run_flagtests, repeat=repeat, progress_callback=progress_callback)
        n_untested = int(self._untested.sum()) if self._untested is not None else 0
        if n_untested:
            warn(f"zScoreIncrements: {n_untested} record(s) were not tested because their gap-free "
                 f"run holds fewer than three records. They keep flag 0.",
                 verbose=self.verbose)
        if self.showplot:
            self.defaultplot(n_iterations=n_iterations)

    def _flagtests(self, iteration) -> tuple[DatetimeIndex, DatetimeIndex, int]:
        """Perform tests required for this flag"""

        s = self.filteredseries.copy()

        doublediff_abs, diff_to_prev_abs, diff_to_next_abs = double_diff_absolute(s=s)

        # Run z-score test for all three diff series
        flag_collect = Series(index=doublediff_abs.index, data=doublediff_abs)
        for diff_ix, diff in enumerate([doublediff_abs, diff_to_prev_abs, diff_to_next_abs]):
            flagtest_zscore = zScore(series=diff, thres_zscore=self.thres_zscore,
                                     plottitle=f"z-score of {self.series.name} increments",
                                     showplot=False, verbose=False)
            flagtest_zscore.calc(repeat=False)
            flag_zscore = flagtest_zscore.get_flag()
            if diff_ix == 0:
                flag_collect = flag_zscore.copy()
            else:
                flag_collect = flag_collect.add(flag_zscore)


        # import matplotlib.pyplot as plt
        # flag_collect.plot()
        # plt.show()

        # increment.name = 'INCREMENT'
        # Run z-score test on increments and get resulting flag
        # flagtest_zscore = zScore(series=increment, thres_zscore=self.thres_zscore,
        #                          plottitle=f"z-score of {self.series.name} increments",
        #                          showplot=False, verbose=False)
        # flagtest_zscore.calc(repeat=False)
        # flag_zscore = flagtest_zscore.get_flag()

        # import pandas as pd
        # import matplotlib.pyplot as plt
        # df = pd.DataFrame(
        #     {
        #         'series': s,
        #         'doublediff_abs': doublediff_abs,
        #         'flag_zscore': flag_collect,
        #     }
        # )
        # df.plot(subplots=True)
        # plt.show()

        rejected = flag_collect == 6  # z-score flags for all three diffs are 2 and 3*2=6
        # flag_collect is NaN at run edges, where one increment is missing (L439).
        rejected |= self._run_edge_test(s, doublediff_abs, diff_to_prev_abs, diff_to_next_abs)
        ok = s.notna() & ~rejected
        ok = ok[ok].index
        rejected = rejected[rejected].index
        n_outliers = len(rejected)

        if self.verbose:
            detail(f"ITERATION#{iteration}: Total found outliers: {n_outliers} values",
                   verbose=self.verbose)

        return ok, rejected, n_outliers

    def _run_edge_test(self, s: Series, doublediff_abs: Series, diff_to_prev_abs: Series,
                       diff_to_next_abs: Series) -> Series:
        """Test the records at the start and end of each gap-free run of *s*.

        Without this test a record next to a missing record was never judged:
        at least two of its three increments are NaN (L439). The four tests are
        listed in the class docstring. Each uses the statistics of the increment
        it stands for, from the same series as the inner records. Returns a
        boolean Series, True for rejected records.
        """
        valid = s.notna()
        before, after = s.shift(1), s.shift(-1)
        rejected = Series(False, index=s.index)

        # Start of a run: the next two records exist, the previous one does not.
        # End of a run: mirrored.
        start = valid & before.isna() & after.notna() & s.shift(-2).notna()
        end = valid & after.isna() & before.notna() & s.shift(2).notna()

        untested = (valid & ~(before.notna() & after.notna()) & ~start & ~end)
        untested = untested.reindex(self.series.index, fill_value=False)
        # A record removed by an earlier iteration was tested, so it drops out here.
        self._untested = untested if self._untested is None else self._untested & untested

        if not (start | end).any():
            return rejected

        def extreme(values: Series, increments: Series) -> Series:
            # Same z-score as zScore: mean and population SD of the increment series.
            inc = increments.dropna()
            return np.abs((values - np.mean(inc)) / np.std(inc)) > self.thres_zscore

        for edge, x1, x2, available, missing in (
                (start, after, s.shift(-2), diff_to_next_abs, diff_to_prev_abs),
                (end, before, s.shift(2), diff_to_prev_abs, diff_to_next_abs)):
            increment = (s - x1).abs()
            extrapolation = (s - (2 * x1 - x2)).abs()
            rejected |= (edge
                         & extreme(increment, available)
                         & extreme(extrapolation, missing)
                         & extreme(increment + extrapolation, doublediff_abs)
                         & extreme((s - x2).abs(), missing))
        return rejected


