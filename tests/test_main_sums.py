"""Tests of the points from the full test with CH-OE2: the main u* scenario in the sums per
year, the warning about months with bad data, and fewer warnings for part years."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from test_chain_safety import _SiteCase


def _chain_data():
    """NEE, GPP and RECO of three scenarios. The median of each variable is from another one."""
    ix = pd.date_range('2021-01-01 00:15', '2021-12-31 23:45', freq='30min')
    sums = {'CUT_16': (-285.0, 2650.0, 2365.0), 'CUT_50': (-215.0, 2654.0, 2439.0),
            'CUT_84': (-224.0, 2662.0, 2438.0)}
    df, nee, parts = pd.DataFrame(index=ix), {}, {}
    for scenario, values in sums.items():
        names = [f'NEE_{scenario}_gfXG', f'GPP_NT_DV_{scenario}', f'RECO_NT_DV_{scenario}']
        for name, value in zip(names, values, strict=True):
            df[name] = 0.0
            df.iloc[0, df.columns.get_loc(name)] = value
        nee[scenario], parts[scenario] = names[0], names[1:]
    scenarios = SimpleNamespace(reference_labels=(),
                                percentiles={'CUT_16': 16, 'CUT_50': 50, 'CUT_84': 84})
    return SimpleNamespace(
        meta=SimpleNamespace(outname='NEE', fluxcol='FC'), fpc_df=df,
        levels=SimpleNamespace(ustar_scenarios=scenarios, ustar_reference=None),
        gapfilled_cols=lambda: {'xgb': nee}, partitioned_cols=lambda: {'nt_dv': parts},
        main_gapfill_method=lambda: 'xgb')


class TestMainSum(unittest.TestCase):

    def test_the_sums_of_a_year_belong_together(self):
        from diive.flux.postprocessingchain import annual_budget
        data = _chain_data()
        nee, gpp, reco = (annual_budget(data, variable=v) for v in ('NEE', 'GPP', 'RECO'))
        self.assertEqual(nee.main_member, {'ustar': 'CUT_50', 'gapfilling': 'xgb'})
        self.assertEqual(gpp.main_member, {'ustar': 'CUT_50', 'partitioning': 'nt_dv'})
        rows = [b.table.loc[2021] for b in (nee, gpp, reco)]
        self.assertEqual([r['main'] for r in rows], [-215, 2654, 2439])
        self.assertEqual(rows[2]['main'] - rows[1]['main'], rows[0]['main'])
        self.assertNotEqual(rows[2]['median'] - rows[1]['median'], rows[0]['median'])
        self.assertEqual(nee.to_dict()['years']['2021']['main'], -215)
        from matplotlib.figure import Figure
        ax = Figure().add_subplot()
        nee.plot(ax=ax, showplot=False)
        self.assertIn('CUT_50 -215', ax.get_title(loc='left'))

    def test_ref_scenario_first(self):
        from diive.flux.postprocessingchain import annual_budget
        data = _chain_data()
        data.levels.ustar_reference = SimpleNamespace(scenario='CUT_84')
        self.assertEqual(annual_budget(data).table.loc[2021, 'main'], -224)

    def test_percentile_from_the_label_of_given_thresholds(self):
        # ustar_thresholds and ustar_labels in the site file: Level 3.3 stores no percentiles
        from diive.flux.postprocessingchain import annual_budget
        from diive.flux.postprocessingchain.levels._shared import middle_scenario
        data = _chain_data()
        data.levels.ustar_scenarios = None
        for labels, main in ((['CUT_50', 'CUT_84'], 'CUT_50'),
                             (['CUT_50', 'CUT_16', 'CUT_84'], 'CUT_50'),
                             (['CUT_16', 'CUT_84'], 'CUT_16'),
                             (['VUT_1625', 'VUT_4875', 'VUT_84'], 'VUT_4875'),
                             (['low', 'mid', 'high'], 'mid'),
                             (['CUT_50', 'CUT_5', 'CUT_95'], 'CUT_50'),
                             (['CUT_5', 'CUT_16'], 'CUT_16'),
                             # positions, not percentiles
                             (['CUT_0', 'CUT_1', 'CUT_2'], 'CUT_1'),
                             ([f'CUT_{i}' for i in range(13)], 'CUT_6')):
            with self.subTest(labels):
                self.assertEqual(middle_scenario(data, labels), main)
        nee = annual_budget(data, scenarios=['CUT_50', 'CUT_84'])
        self.assertEqual(nee.main_member['ustar'], 'CUT_50')
        self.assertEqual(nee.table.loc[2021, 'main'], -215)


class TestBadMonths(unittest.TestCase):

    def _data(self, decisions=(), fluxcol='H'):
        ix = pd.date_range('2023-08-01 00:15', '2023-11-30 23:45', freq='30min')
        rng = np.random.default_rng(1)
        h = pd.Series(rng.normal(20, 50, len(ix)), index=ix)
        h.loc['2023-10'] = rng.normal(0, 400, 1488)
        h.loc['2023-09-01':'2023-09-01'] = 2000.0  # one bad day of a good month
        h.iloc[10:500] = np.nan
        applied = tuple(SimpleNamespace(decision=d) for d in decisions)
        return SimpleNamespace(meta=SimpleNamespace(fluxcol=fluxcol, decisions=applied),
                               full_df=pd.DataFrame({fluxcol: h}))

    def test_month_and_decision(self):
        from diive.flux.postprocessingchain.levels.level32 import (bad_months_text,
                                                                    months_outside_limits)
        months = months_outside_limits(self._data())
        self.assertEqual(list(months), ['2023-10'])
        text = bad_months_text('H', months)
        self.assertIn('H has many values outside -300 to 1000 W m-2 in 2023-10 (', text)
        self.assertEqual(bad_months_text('H', {}), '')
        self.assertEqual(months_outside_limits(self._data(fluxcol='FCH4')), {})
        d = {'action': 'remove', 'start': '2023-10-01', 'end': '2023-10-31'}
        own = SimpleNamespace(variable='H', **d)
        self.assertEqual(months_outside_limits(self._data([own])), {})
        other = SimpleNamespace(variable='LE', **d)
        self.assertEqual(list(months_outside_limits(self._data([other]))), ['2023-10'])


class TestCheckAndRun(_SiteCase):

    def test_warning_in_check_run_and_report(self):
        raw = pd.read_csv(self.csv, dtype=str, keep_default_na=False)
        raw.loc[raw.index[100:300], 'FC'] = '500'
        raw.to_csv(self.tmp / 'bad.csv', index=False)
        text = self.text.replace(self.csv.as_posix(), 'bad.csv')
        code, shown = self._cli('check', self._site(text))
        self.assertEqual(code, 0)
        self.assertIn('WARNING: FC has many values outside -100 to 70 umol m-2 s-1 in 2021-07',
                      shown)
        folder = self._run('bad.diive', text, until='L3.1')
        self.assertIn('WARNING: FC has many values', (folder / 'report.md').read_text('utf-8'))
        self.assertNotIn('FC has many values', self._cli('check', self._site(self.text))[1])


class TestPartitioningWarnings(unittest.TestCase):

    def test_part_year_of_one_day(self):
        """The records of the next year in the last file give no warning, a real year does."""
        from diive.core.utils import console
        from diive.flux.partitioning.nighttime_oneflux import _partition_one_year
        # End times from 19:30 to 24:00 on 31 December, one day, and 30 days
        for first, n, count in ((365 + 19.5 / 24, 10, 0), (1.0, 48, 0), (1.0, 1440, 2)):
            time = np.round((first + np.arange(n) / 48) * 48) / 48
            doy, hr = np.floor(time), np.round((time % 1) * 48) / 2
            nan = np.full(n, np.nan)
            with console.console.capture() as shown:
                _partition_one_year(nee=nan, tair=nan, sw_in=nan, nee_f=nan, tair_f=nan, doy=doy,
                                hr=hr, lat=47.0, year=2024, verbose=2)
            self.assertEqual(shown.get().count('!'), count, shown.get())
            self.assertIn('full-year optimization failed', shown.get())


class TestSetupNote(_SiteCase):

    def test_signal_strength(self):
        from diive.flux.postprocessingchain.sitetemplate import write_site_from_data
        raw = pd.read_csv(self.csv, dtype=str, keep_default_na=False)
        raw['CUSTOM_SIGNAL_STRENGTH_IRGA72_MEAN'] = '95'
        raw.to_csv(self.tmp / 'a.csv', index=False)
        notes = ' '.join(write_site_from_data(self.tmp / 'site', self.tmp / 'a.csv').notes)
        self.assertIn('signal_strength_col = "CUSTOM_SIGNAL_STRENGTH_IRGA72_MEAN"', notes)


if __name__ == '__main__':
    unittest.main()
