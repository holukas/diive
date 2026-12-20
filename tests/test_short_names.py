"""Tests for the short FLUXNET-style names of the main chain results (#471).

Run: pytest tests/test_short_names.py -v
"""
import unittest
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

_NT = dict(ta='TA_1_1_1', sw_in='SW_IN_1_1_1', ta_f='TA_1_1_1', verbose=0)


def _eddypro_input():
    """EddyPro example data (CH-AWS) without the columns init_flux_data computes."""
    from diive.configs.exampledata import load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN
    df, _ = load_exampledata_EDDYPRO_FLUXNET_CSV_30MIN()
    df = df.drop(columns=[c for c in ('SW_IN_POT', 'DAYTIME', 'NIGHTTIME') if c in df.columns])
    for c in ('TA_1_1_1', 'SW_IN_1_1_1'):
        df[c] = df[c].bfill()
    df['VPD_kPa'] = df['VPD_EP'].bfill() * 0.1
    return df


def _chain_to_l32(fluxcol='FC'):
    from diive.flux.postprocessingchain import (
        init_flux_data, make_level32_detector, run_level2, run_level31, run_level32,
    )
    data = init_flux_data(df=_eddypro_input(), fluxcol=fluxcol, site_lat=46.58, site_lon=9.79,
                          utc_offset=1)
    data = run_level2(data, ssitc={'apply': True, 'setflag_timeperiod': None})
    data = run_level31(data) if fluxcol == 'FC' else run_level31(data, set_storage_to_zero=True)
    data, sod = make_level32_detector(data)
    sod.flag_outliers_abslim_test(minval=-1000, maxval=1000, showplot=False, verbose=False)
    sod.addflag()
    return run_level32(data, outlier_detector=sod)


def _ref_thresholds():
    from diive.flux.lowres.ustar_reference import ONEFLUX_REF_PERCENTILES
    thr = {16: 0.10, 50: 0.15, 84: 0.20}
    thr.update({p: 0.05 + 0.002 * p for p in ONEFLUX_REF_PERCENTILES})
    return thr


class TestShortNamesChain(unittest.TestCase):
    """CH-AWS example data to the NEE REF, nighttime ONEFlux and REddyProc, partitioning REF."""

    @classmethod
    def setUpClass(cls):
        from diive.flux.postprocessingchain import (
            run_level33_ustar_detection, run_level41_mds, run_level41_ustar_reference,
            run_level42_partitioning, run_level42_ustar_reference,
        )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cls.l32 = _chain_to_l32()
            d = run_level33_ustar_detection(cls.l32, thresholds=_ref_thresholds(),
                                            reference=True, showplot=False, verbose=False)
            cls.l33 = d
            d = run_level41_mds(d, swin='SW_IN_1_1_1', ta='TA_1_1_1', vpd='VPD_kPa',
                                mode='oneflux')
            d = run_level41_ustar_reference(d, verbose=False)
            cls.ref41 = d
            cls.one = run_level42_partitioning(d, method='nighttime', mode='oneflux', **_NT)
            cls.two = run_level42_partitioning(cls.one, method='nighttime', mode='reddyproc', **_NT)
            cls.data = run_level42_ustar_reference(cls.two, method='nighttime', mode='oneflux',
                                                   **_NT)

    def test_fixed_mapping(self):
        from diive.flux.postprocessingchain import short_name_mapping
        src = self.data.levels.ustar_reference.scenario
        expected = {}
        for s in ('CUT_16', 'CUT_50', 'CUT_84'):
            expected[f'NEE_L3.1_L3.3_{s}_QCF'] = f'NEE_{s}'
        expected[f'NEE_L3.1_L3.3_{src}_QCF'] = 'NEE_CUT_REF'
        for s in ('CUT_16', 'CUT_50', 'CUT_84', 'CUT_REF'):
            expected[f'NEE_L3.1_L3.3_{s}_QCF_gfMDS'] = f'NEE_F_{s}'
            expected[f'FLAG_NEE_L3.1_L3.3_{s}_QCF_gfMDS_ISFILLED'] = f'NEE_F_{s}_QC'
        for tag in ('OF', 'RP'):
            for s in ('CUT_16', 'CUT_50', 'CUT_84'):
                for p in ('GPP', 'RECO'):
                    expected[f'{p}_NT_{tag}_{s}'] = f'{p}_NT_{tag}_{s}'
        for p in ('GPP', 'RECO'):
            expected[f'{p}_NT_OF_CUT_REF'] = f'{p}_NT_OF_CUT_REF'
        mapping = short_name_mapping(self.data)
        self.assertEqual(mapping, expected)
        # Export order: measured, gap-filled with flag, partitioning
        self.assertEqual(list(mapping.values())[:5],
                         ['NEE_CUT_16', 'NEE_CUT_50', 'NEE_CUT_84', 'NEE_CUT_REF', 'NEE_F_CUT_16'])
        # The 40 REF versions are not exported, the REF scenario only as REF
        self.assertFalse(any('_0125' in v or src in v for v in mapping.values()))

    def test_implementation_tag_only_with_two_implementations(self):
        from diive.flux.postprocessingchain import short_name_mapping
        shorts = set(short_name_mapping(self.one).values())
        self.assertIn('GPP_NT_CUT_50', shorts)
        self.assertIn('RECO_NT_CUT_84', shorts)
        self.assertFalse(any('_OF' in s or '_RP' in s for s in shorts))

    def test_values(self):
        from diive.flux.postprocessingchain import short_name_df, short_name_mapping
        before = list(self.data.fpc_df.columns)
        df = short_name_df(self.data)
        self.assertEqual(list(self.data.fpc_df.columns), before)
        mapping = short_name_mapping(self.data)
        self.assertEqual(list(df.columns), list(mapping.values()))
        self.assertTrue(df.index.equals(self.data.fpc_df.index))
        for long, short in mapping.items():
            if short.endswith('_QC'):
                continue
            pd.testing.assert_series_equal(df[short], self.data.fpc_df[long], check_names=False)
        # MDS flag in FLUXNET QC classes, as ONEFlux writes NEE_..._QC
        mds = self.data.levels.level41_mds
        ref = self.data.levels.ustar_reference
        for s, scen in (('CUT_16', 'CUT_16'), ('CUT_50', 'CUT_50'), ('CUT_84', 'CUT_84'),
                        ('CUT_REF', ref.scenario)):
            qc = df[f'NEE_F_{s}_QC']
            np.testing.assert_array_equal(qc.to_numpy(), mds[scen].get_qc().to_numpy())
            self.assertTrue(set(qc.dropna().unique()) <= {0.0, 1.0, 2.0, 3.0})
            self.assertTrue(((qc == 0) == df[f'NEE_{s}'].notna()).all())

    def test_method(self):
        from diive.flux.postprocessingchain import short_name_mapping
        with self.assertRaisesRegex(ValueError, "not a Level 4.1 gap-filling method"):
            short_name_mapping(self.data, method='MDS')
        with self.assertRaisesRegex(ValueError, r"No Level 4.1 results of method='xgb'.*\['mds'\]"):
            short_name_mapping(self.data, method='xgb')

    def test_xgboost(self):
        from diive.core.ml.feature_engineer import FeatureEngineer
        from diive.flux.postprocessingchain import (
            run_level41_xgb, short_name_df, short_name_mapping,
        )
        engineer = FeatureEngineer(target_col='_target_', features_lag=[-1, 1],
                                   vectorize_timestamps=True, verbose=0)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            d = run_level41_xgb(self.ref41, features=['TA_1_1_1', 'SW_IN_1_1_1', 'VPD_kPa'],
                                engineer=engineer, n_estimators=20, random_state=42, verbose=0)
        src = d.levels.ustar_reference.scenario
        mapping = short_name_mapping(d, method='xgb')
        # Without method=, _F comes from the main method: XGBoost before MDS (#472)
        self.assertEqual(d.main_gapfill_method(), 'xgb')
        self.assertEqual(short_name_mapping(d), mapping)
        self.assertEqual(mapping[f'NEE_L3.1_L3.3_{src}_QCF_gfXG'], 'NEE_F_CUT_REF')
        self.assertEqual(mapping['NEE_L3.1_L3.3_CUT_50_QCF_gfXG'], 'NEE_F_CUT_50')
        self.assertEqual(mapping['FLAG_NEE_L3.1_L3.3_CUT_50_QCF_gfXG_ISFILLED'], 'NEE_F_CUT_50_QC')
        df = short_name_df(d, method='xgb')
        # Machine-learning flags are copied: 0 measured, 1 model, 2 fallback model
        pd.testing.assert_series_equal(
            df['NEE_F_CUT_50_QC'], d.fpc_df['FLAG_NEE_L3.1_L3.3_CUT_50_QCF_gfXG_ISFILLED'],
            check_names=False)
        self.assertTrue(set(df['NEE_F_CUT_50_QC'].dropna().unique()) <= {0.0, 1.0, 2.0})
        # MDS stays available
        self.assertIn('NEE_L3.1_L3.3_CUT_50_QCF_gfMDS', short_name_mapping(d, method='mds'))

    def test_before_gapfilling(self):
        from diive.flux.postprocessingchain import short_name_mapping
        mapping = short_name_mapping(self.l33)
        self.assertEqual(list(mapping.values()), ['NEE_CUT_16', 'NEE_CUT_50', 'NEE_CUT_84'])
        # Before Level 3.3: the flux of the last level, without suffix
        name = str(self.l32.filteredseries.name)
        self.assertEqual(short_name_mapping(self.l32), {name: 'NEE'})


class TestShortNamesWithoutUstar(unittest.TestCase):
    """H with the label CUT_NONE (no u* filter) gets no scenario suffix."""

    def test_sensible_heat(self):
        from diive.flux.postprocessingchain import (
            run_level33_constant_ustar, run_level41_mds, short_name_df, short_name_mapping,
        )
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            d = run_level33_constant_ustar(_chain_to_l32('H'), thresholds=[0],
                                           threshold_labels=['CUT_NONE'], showplot=False,
                                           verbose=False)
            d = run_level41_mds(d, swin='SW_IN_1_1_1', ta='TA_1_1_1', vpd='VPD_kPa')
        mapping = short_name_mapping(d)
        self.assertEqual(list(mapping.values()), ['H', 'H_F', 'H_F_QC'])
        measured = str(d.levels.filteredseries_level33_qcf['CUT_NONE'].name)
        self.assertEqual(mapping[measured], 'H')
        df = short_name_df(d)
        self.assertEqual(df['H_F'].isna().sum(), d.fpc_df[d.gapfilled_cols()['mds']['CUT_NONE']]
                         .isna().sum())


def _fake(labels, gapfilled=None, names=None):
    """A minimal chain result: L3.3 scenarios and an optional MDS fill."""
    ix = pd.date_range('2024-06-01 00:15', periods=48, freq='30min')
    names = names or {s: f'NEE_{i}_QCF' for i, s in enumerate(labels)}
    filtered = {s: pd.Series(1.0, index=ix, name=names[s]) for s in labels}
    fpc_df = pd.DataFrame({n: 1.0 for n in names.values()}, index=ix)
    methods, cols = {}, {}
    for s, col in (gapfilled or {}).items():
        flag = f'FLAG_{col}_ISFILLED'
        fpc_df[col], fpc_df[flag] = 1.0, 0.0
        methods[s] = SimpleNamespace(gapfilling_df_=pd.DataFrame(columns=[col, flag]))
        cols[s] = col
    levels = SimpleNamespace(
        filteredseries_level33_qcf=filtered, ustar_scenarios=None, ustar_reference=None,
        level41_methods=lambda: {'mds': methods} if methods else {},
        level42_variants=lambda: {}, partitioning_reference={}, has_level42=lambda: False)
    return SimpleNamespace(fpc_df=fpc_df, filteredseries=None, levels=levels,
                           meta=SimpleNamespace(outname='NEE'),
                           gapfilled_cols=lambda: {'mds': cols},
                           main_gapfill_method=lambda: 'mds' if methods else None)


class TestShortNameChecks(unittest.TestCase):

    def test_collision_raises(self):
        from diive.flux.postprocessingchain import short_name_mapping
        # Measured flux of scenario 'F' and gap-filled flux of CUT_NONE are both NEE_F
        data = _fake(['CUT_NONE', 'F'], gapfilled={'CUT_NONE': 'NEE_0_QCF_gfMDS'})
        with self.assertRaisesRegex(ValueError, "collision: 'NEE_F' from"):
            short_name_mapping(data)

    def test_long_name_used_twice_raises(self):
        from diive.flux.postprocessingchain import short_name_mapping
        data = _fake(['CUT_16', 'CUT_84'], names={'CUT_16': 'NEE_X', 'CUT_84': 'NEE_X'})
        with self.assertRaisesRegex(ValueError, "two short names"):
            short_name_mapping(data)

    def test_missing_column_raises(self):
        from diive.flux.postprocessingchain import short_name_mapping
        data = _fake(['CUT_50'])
        data.fpc_df = data.fpc_df.drop(columns='NEE_0_QCF')
        with self.assertRaisesRegex(RuntimeError, 'not in data.fpc_df'):
            short_name_mapping(data)

    def test_no_level_raises(self):
        from diive.flux.postprocessingchain import short_name_mapping
        data = _fake([])
        with self.assertRaisesRegex(RuntimeError, 'no level has run'):
            short_name_mapping(data)

    def test_synthetic_mapping(self):
        from diive.flux.postprocessingchain import short_name_mapping
        data = _fake(['CUT_16', 'VUT_REF'], gapfilled={'CUT_16': 'G16'})
        self.assertEqual(short_name_mapping(data), {
            'NEE_0_QCF': 'NEE_CUT_16', 'NEE_1_QCF': 'NEE_VUT_REF',
            'G16': 'NEE_F_CUT_16', 'FLAG_G16_ISFILLED': 'NEE_F_CUT_16_QC'})

    def test_mds_flag_to_fluxnet_qc(self):
        from diive.flux.postprocessingchain.shortnames import _mds_qc
        flag = pd.Series([0, 1007, 1021, 1063, 2014, 2035, 3001, 3002, 3010, np.nan])
        np.testing.assert_array_equal(_mds_qc(flag).to_numpy(),
                                      [0, 1, 2, 3, 1, 3, 1, 2, 3, np.nan])


if __name__ == '__main__':
    unittest.main()
