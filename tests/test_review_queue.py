"""Tests for the review queue of the flux post-processing chain (#465).

Run: pytest tests/test_review_queue.py -v
"""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd


def _index(days=10, start='2024-06-01 00:15'):
    return pd.date_range(start, periods=days * 48, freq='30min', name='TIMESTAMP_MIDDLE')


def _levels(**kw):
    base = dict(level2_qcf=None, level31_qcf=None, level32_qcf=None,
                filteredseries_level33_qcf={}, ustar_scenarios=None, ustar_detection=None,
                has_level41=lambda: False, has_level42=lambda: False)
    base.update(kw)
    return SimpleNamespace(**base)


def _meta(fluxcol='FC', outname='NEE'):
    return SimpleNamespace(fluxcol=fluxcol, outname=outname, ustarcol='USTAR',
                           night_col='NIGHTTIME')


class TestQcfCheck(unittest.TestCase):

    def _data(self):
        ix = _index()
        night = ((ix.hour < 6) | (ix.hour >= 18)).astype(int)
        series = pd.Series(1.0, index=ix, name='FC_L3.1')
        filtered = series.copy()
        days = ix.normalize()
        is_night = night == 1
        # All nighttime records of 3 and 4 June rejected: one item over two days
        filtered[is_night & days.isin(pd.to_datetime(['2024-06-03', '2024-06-04']))] = np.nan
        # Daytime of 6 June: 9 of 24 rejected (below the default share)
        day6 = np.flatnonzero(~is_night & (days == '2024-06-06'))
        filtered.iloc[day6[:9]] = np.nan
        # Daytime of 8 June: 15 of 24 rejected
        day8 = np.flatnonzero(~is_night & (days == '2024-06-08'))
        filtered.iloc[day8[:15]] = np.nan
        qcf = SimpleNamespace(series=series, filteredseries=filtered)
        fpc_df = pd.DataFrame({'FC': series, 'NIGHTTIME': night}, index=ix)
        return SimpleNamespace(fpc_df=fpc_df, meta=_meta(), levels=_levels(level32_qcf=qcf))

    def test_periods_and_rank(self):
        from diive.flux.postprocessingchain import review_queue, review_table
        items = review_queue(self._data(), checks='qcf')
        self.assertEqual(len(items), 2)
        first, second = items
        self.assertEqual((first.kind, first.part, first.start, first.end, first.rank),
                         ('qcf_rejection', 'nighttime', '2024-06-03', '2024-06-04', 48))
        self.assertEqual(first.measure, 1.0)
        self.assertEqual(first.variable, 'FC_L3.1')
        self.assertEqual((second.part, second.start, second.end, second.rank),
                         ('daytime', '2024-06-08', '2024-06-08', 15))
        self.assertAlmostEqual(second.measure, 15 / 24)
        self.assertIn('L3.2 QCF', second.suggestion)
        table = review_table(items)
        self.assertEqual(table['rank'].tolist(), [48, 15])
        self.assertIn('decision_variable', table.columns)

    def test_thresholds(self):
        from diive.flux.postprocessingchain import review_queue
        data = self._data()
        items = review_queue(data, checks=['qcf'], qcf_max_rejected=0.3)
        self.assertEqual([i.start for i in items], ['2024-06-03', '2024-06-08', '2024-06-06'])
        # Two-day periods: 7+8 June has 15 of 48 daytime records rejected
        items = review_queue(data, checks=['qcf'], qcf_period_days=2, qcf_max_rejected=0.3)
        self.assertEqual([(i.start, i.end) for i in items],
                         [('2024-06-03', '2024-06-04'), ('2024-06-07', '2024-06-08')])
        self.assertEqual(review_queue(data, checks=['qcf'], qcf_min_records=25), [])
        self.assertEqual(len(review_queue(data, checks=['qcf'], max_items=1)), 1)
        with self.assertRaisesRegex(ValueError, 'unknown check'):
            review_queue(data, checks=['nope'])
        with self.assertRaisesRegex(ValueError, 'unknown QCF level'):
            review_queue(data, checks=['qcf'], qcf_level='L4.1')
        # A level that did not run gives no items
        self.assertEqual(review_queue(data, checks=['qcf'], qcf_level='L2'), [])

    def test_decision_args(self):
        from diive.flux.postprocessingchain import DecisionLog, review_queue
        data = self._data()
        item = review_queue(data, checks='qcf')[0]
        with self.assertRaisesRegex(ValueError, 'reason is required'):
            DecisionLog().add(**item.decision_args())
        log = DecisionLog().add(**item.decision_args(reason='sonic heating', author='XY'))
        d = log.decisions[0]
        self.assertEqual((d.variable, d.action, d.start, d.end, d.reason, d.author),
                         ('FC', 'remove', '2024-06-03', '2024-06-04', 'sonic heating', 'XY'))
        out, applied = log.apply(data.fpc_df)
        # The decision covers day and night of the two days
        self.assertEqual(applied[0].n_records, 96)
        self.assertTrue(out.loc['2024-06-03':'2024-06-04', 'FC'].isna().all())
        self.assertEqual(int(out['FC'].isna().sum()), 96)
        args = item.decision_args(reason='r', start='2024-06-03 18:00', end='2024-06-04 06:00')
        self.assertEqual((args['start'], args['end']), ('2024-06-03 18:00', '2024-06-04 06:00'))


    def test_item_view_and_covering_decisions(self):
        from diive.flux.postprocessingchain import DecisionLog, review_queue
        from diive.flux.postprocessingchain.resultview import REMOVED
        from diive.flux.postprocessingchain.review import covering_decisions, item_view
        data = self._data()
        item = review_queue(data, checks='qcf')[0]
        view = item_view(data, item, margin_days=1)
        self.assertEqual(view.marks, REMOVED)
        # 3 and 4 June with one day before and after
        self.assertEqual(view.values.index[0], pd.Timestamp('2024-06-02 00:15'))
        self.assertEqual(view.values.index[-1], pd.Timestamp('2024-06-05 23:45'))
        self.assertEqual(int((view.reference.notna() & view.values.isna()).sum()), 48)
        log = (DecisionLog().add('FC', 'remove', '2024-06-04 12:00', '2024-06-06', 'a')
               .add('LE', 'remove', '2024-06-03', '2024-06-03', 'other variable')
               .add('FC', 'remove', '2024-06-05', '2024-06-06', 'after the item'))
        self.assertEqual([d.reason for d in covering_decisions(item, log)], ['a'])

class TestGapCheck(unittest.TestCase):

    def test_long_gap_in_middle_scenario(self):
        from diive.flux.postprocessingchain import review_queue
        ix = _index(days=30)
        series = {}
        for scen in ('CUT_16', 'CUT_50', 'CUT_84'):
            s = pd.Series(1.0, index=ix, name=f'NEE_L3.3_{scen}_QCF')
            s.iloc[100:244] = np.nan  # 3 days in every scenario
            series[scen] = s
        series['CUT_50'].iloc[500:884] = np.nan  # 8 days in CUT_50 only
        scenarios = SimpleNamespace(percentiles={'CUT_16': 16, 'CUT_50': 50, 'CUT_84': 84})
        data = SimpleNamespace(fpc_df=pd.DataFrame(index=ix), meta=_meta(),
                               levels=_levels(filteredseries_level33_qcf=series,
                                              ustar_scenarios=scenarios))
        items = review_queue(data, checks='gaps')
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual((item.kind, item.variable, item.rank), ('long_gap', 'NEE_L3.3_CUT_50_QCF', 384))
        self.assertEqual(item.measure, 8.0)
        self.assertEqual((item.start, item.end), (ix[500].isoformat(sep=' '),
                                                  ix[883].isoformat(sep=' ')))
        self.assertEqual(len(review_queue(data, checks='gaps', gap_min_days=3)), 2)
        # The decision period covers exactly the records of the gap
        from diive.preprocessing.decisions import DecisionLog
        log = DecisionLog().add(**item.decision_args(reason='r'))
        self.assertEqual(int(log.decisions[0].mask(ix).sum()), 384)


class TestBudgetCheck(unittest.TestCase):

    def _data(self):
        ix = pd.date_range('2021-01-01 00:15', '2022-12-31 23:45', freq='30min',
                           name='TIMESTAMP_MIDDLE')
        # Annual sums per method and scenario: wide in 2021, narrow in 2022
        sums = {'mds': {'CUT_16': (80, 100), 'CUT_50': (100, 101), 'CUT_84': (120, 102)},
                'rf': {'CUT_16': (90, 100), 'CUT_50': (110, 101), 'CUT_84': (130, 103)}}
        df, cols, targets = {}, {}, {}
        for method, by_scen in sums.items():
            cols[method], targets[method] = {}, {}
            for scen, (y1, y2) in by_scen.items():
                col = f"NEE_{scen}_gf{method.upper()}"
                s = pd.Series(0.0, index=ix)
                s.iloc[0], s.iloc[-1] = y1, y2
                df[col] = s
                cols[method][scen] = col
                targets[method][scen] = f"NEE_{scen}"
        for scen in ('CUT_16', 'CUT_50', 'CUT_84'):
            t = pd.Series(0.0, index=ix)
            t.iloc[10:30] = np.nan       # 20 records filled in 2021
            t.iloc[-5:] = np.nan         # 5 in 2022
            df[f"NEE_{scen}"] = t
        scenarios = SimpleNamespace(reference_labels=(),
                                    percentiles={'CUT_16': 16, 'CUT_50': 50, 'CUT_84': 84})
        return SimpleNamespace(
            fpc_df=pd.DataFrame(df), meta=_meta(fluxcol='FX'),
            levels=_levels(ustar_scenarios=scenarios, has_level41=lambda: True),
            gapfilled_cols=lambda: cols, nongapfilled_cols=lambda: targets,
            main_gapfill_method=lambda: 'rf')

    def test_spread(self):
        from diive.flux.postprocessingchain import review_queue
        data = self._data()
        items = review_queue(data, checks='budget')
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual((item.kind, item.variable, item.start, item.end, item.rank),
                         ('budget_spread', 'NEE', '2021-01-01', '2021-12-31', 20))
        self.assertEqual(item.measure, 40.0)  # the main method (rf) only
        self.assertIn('u* threshold', item.suggestion)
        self.assertEqual(item.decision_variable, 'FX')
        # 2022 has a range of 3 around a median of 101
        items = review_queue(data, checks='budget', budget_max_spread=0.02)
        self.assertEqual([i.start for i in items], ['2021-01-01', '2022-01-01'])
        self.assertEqual(items[1].rank, 5)


class TestUstarCheck(unittest.TestCase):

    def test_failed_year(self):
        from diive.flux.postprocessingchain import review_queue
        ix = pd.date_range('2021-01-01 00:15', '2022-12-31 23:45', freq='30min')
        flux = pd.Series(1.0, index=ix)
        flux.iloc[:100] = np.nan
        det = SimpleNamespace(
            annual_stats_=pd.DataFrame({'p16': [np.nan, 0.1], 'p50': [np.nan, 0.2]},
                                       index=pd.Index([2021, 2022], name='year')),
            failures_={2021: {'mp': 'a bootstrap draw failed', 'cp': 'too few records'}},
            samples_={2021: {'mp': np.full(100, np.nan), 'cp': np.full(100, np.nan)}})
        data = SimpleNamespace(fpc_df=pd.DataFrame({'FC': flux}), meta=_meta(),
                               levels=_levels(ustar_detection=det))
        items = review_queue(data, checks='ustar')
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual((item.kind, item.variable, item.start, item.end, item.measure),
                         ('ustar_failed', 'USTAR', '2021-01-01', '2021-12-31', 0.0))
        self.assertEqual(item.rank, 17520 - 100)
        self.assertIn('MP: a bootstrap draw failed', item.suggestion)
        # No detection: no items
        data.levels.ustar_detection = None
        self.assertEqual(review_queue(data, checks='ustar'), [])


class TestReviewQueueChain(unittest.TestCase):
    """The queue on a real chain result (CH-AWS example data)."""

    @classmethod
    def setUpClass(cls):
        import sys
        sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
        from test_postprocessingchain import _eddypro_input
        from diive.flux.postprocessingchain import FluxConfig, init_flux_data, run_chain
        df = _eddypro_input()
        data = init_flux_data(df=df, fluxcol='FC', site_lat=46.583056, site_lon=9.790639,
                              utc_offset=1)
        cfg = FluxConfig(
            fluxcol='FC',
            ustar_thresholds=[0.05, 0.1, 0.15], ustar_labels=['CUT_16', 'CUT_50', 'CUT_84'],
            outlier_sigma_daytime=5.5, outlier_sigma_nighttime=5.5,
            level2_test_settings={'ssitc': {'apply': True, 'setflag_timeperiod': None}},
            gapfill_main='mds', gapfill_rf=False, gapfill_xgb=False, gapfill_mds=True,
            mds_swin='SW_IN_1_1_1', mds_ta='TA_1_1_1', mds_vpd='VPD_kPa',
        )
        cls.data = run_chain(data, cfg)

    def test_queue(self):
        from diive.flux.postprocessingchain import DecisionLog, review_queue, review_table
        items = review_queue(self.data, qcf_max_rejected=0.3, gap_min_days=1,
                             budget_max_spread=0.0)
        kinds = {i.kind for i in items}
        self.assertTrue(kinds <= {'qcf_rejection', 'long_gap', 'budget_spread'})
        self.assertIn('budget_spread', kinds)
        ranks = [i.rank for i in items]
        self.assertEqual(ranks, sorted(ranks, reverse=True))
        self.assertEqual(len(review_table(items)), len(items))
        log = DecisionLog()
        for item in items:
            log = log.add(**item.decision_args(reason='check'))
        self.assertEqual(len(log.decisions), len(items))
        self.assertTrue(all(d.variable == 'FC' for d in log.decisions))


    def test_item_views(self):
        from diive.flux.postprocessingchain import review_queue
        from diive.flux.postprocessingchain.resultview import FILLED
        from diive.flux.postprocessingchain.review import item_view
        items = review_queue(self.data, qcf_max_rejected=0.3, gap_min_days=1,
                             budget_max_spread=0.0)
        for item in items:
            view = item_view(self.data, item)
            self.assertIsNotNone(view, item.kind)
            self.assertGreater(view.values.count(), 0, item.kind)
        gap = next(i for i in items if i.kind == 'long_gap')
        view = item_view(self.data, gap, margin_days=0)
        self.assertEqual(view.marks, FILLED)
        self.assertEqual(str(view.values.index[0]), gap.start)
        self.assertEqual(str(view.values.index[-1]), gap.end)
        # The gap is filled, the measured flux has no value in it
        self.assertEqual(view.reference.count(), 0)
        self.assertEqual(view.values.count(), len(view.values))

if __name__ == '__main__':
    unittest.main()
