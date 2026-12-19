import unittest

import numpy as np
import pandas as pd

import diive.configs.exampledata as ed
from diive.variables import add_impulse_noise
from diive.preprocessing.outlier_detection import AbsoluteLimits, AbsoluteLimitsDaytimeNighttime
from diive.preprocessing.outlier_detection.hampel import Hampel, HampelDaytimeNighttime
from diive.preprocessing.outlier_detection import zScoreIncrements
from diive.preprocessing.outlier_detection import LocalSD
from diive.preprocessing.outlier_detection import LocalOutlierFactorAllData
from diive.preprocessing.outlier_detection import TrimLow
from diive.preprocessing.outlier_detection import zScore, zScoreRolling
from diive.preprocessing.qaqc import MissingValues


# kudos https://medium.com/@ms_somanna/guide-to-adding-noise-to-your-data-using-python-and-numpy-c8be815df524

class TestOutlierDetection(unittest.TestCase):

    def test_zscore_rolling(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-15,
                                    factor_high=14,
                                    contamination=0.03,
                                    seed=42)  # Add impulse noise (spikes)

        # Checks on noise data, make sure we have outliers, i.e., greater or less than the specified limits
        self.assertGreater(s_noise.max(), 22)
        self.assertLess(s_noise.min(), 10)

        zsr = zScoreRolling(
            series=s_noise,
            thres_zscore=4,
            winsize=50,
            showplot=True,
            verbose=False
        )
        zsr.calc()
        flag = zsr.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Checks on bad data
        badmean = checkdf.loc[checkdf.flag == 2, 's_noise'].mean()
        self.assertEqual(badmean, 176.562204534145)
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 338.9234661966423)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -40.33549755756406)
        self.assertEqual(baddata_stats.loc['count']['flag'], 40)
        self.assertEqual(baddata_stats.loc['min']['flag'], 2)
        self.assertEqual(baddata_stats.loc['max']['flag'], 2)
        self.assertEqual(baddata_stats.loc['count']['s_noise'], 40)

        # Checks on good data
        goodmean = checkdf.loc[checkdf.flag == 0, 's_noise'].mean()
        self.assertEqual(goodmean, 13.98556573961263)
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 28.472316256494835)
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], 2.151442210229117)
        self.assertEqual(gooddata_stats.loc['min']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['max']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['count']['s_noise'], 1448)

    def test_missing_values(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        # Delete some data points
        s.iloc[500:600] = np.nan
        s.iloc[721:791] = np.nan
        mv = MissingValues(series=s)
        mv.calc()
        flag = mv.get_flag()
        n_missing_vals = int(flag.loc[flag == 2].count())
        n_available_vals = int(flag.loc[flag == 0].count())
        n_total_vals = n_available_vals + n_missing_vals
        self.assertEqual(n_missing_vals, int(s.isnull().sum()))
        self.assertEqual(n_available_vals, int(s.count()))
        self.assertEqual(n_total_vals, len(s))

    def test_trim_low_nt(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-15,
                                    factor_high=14,
                                    contamination=0.03,
                                    seed=42)  # Add impulse noise (spikes)

        # Checks on noise data, make sure we have outliers, i.e., greater or less than the specified limits
        self.assertGreater(s_noise.max(), 22)
        self.assertLess(s_noise.min(), 10)

        trm = TrimLow(
            series=s_noise,
            trim_daytime=False,
            trim_nighttime=True,
            lower_limit=10,
            showplot=False,
            verbose=False,
            lat=46.81533,
            lon=9.85591,
            utc_offset=1
        )
        trm.calc()
        flag = trm.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Counts encode the potrad day/night split (ONEFlux/FLUXNET parity) at the
        # CH-DAV coordinates: 184 nighttime records are below 10, so TrimLow flags
        # them plus the 184 highest nighttime values (368). Records at the twilight
        # edges decide the split, so the counts change with the site coordinates.
        # Checks on bad data
        badmean = checkdf.loc[checkdf.flag == 2, 's_noise'].mean()
        self.assertEqual(badmean, 20.160679858072996)
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 338.9234661966423)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -12.230067031003944)
        self.assertEqual(baddata_stats.loc['count']['flag'], 368)
        self.assertEqual(baddata_stats.loc['min']['flag'], 2)
        self.assertEqual(baddata_stats.loc['max']['flag'], 2)
        self.assertEqual(baddata_stats.loc['count']['s_noise'], 368)

        # Checks on good data
        goodmean = checkdf.loc[checkdf.flag == 0, 's_noise'].mean()
        self.assertEqual(goodmean, 17.762908200494664)
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 338.3652327597214)
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], -40.33549755756406)
        self.assertEqual(gooddata_stats.loc['min']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['max']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['count']['s_noise'], 1120)

    def test_hampel_filter_daytime_nighttime(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-12,
                                    factor_high=17,
                                    contamination=0.07,
                                    seed=42)  # Add impulse noise (spikes)

        # Checks on noise data, make sure we have outliers, i.e., greater or less than the specified limits
        self.assertGreater(s_noise.max(), 22)
        self.assertLess(s_noise.min(), 10)

        ham = HampelDaytimeNighttime(
            series=s_noise,
            n_sigma_daytime=5.5,
            n_sigma_nighttime=5.5,
            window_length=48 * 3,
            use_differencing=False,
            separate_day_night=True,
            showplot=False,
            verbose=False,
            lat=46.81533,
            lon=9.85591,
            utc_offset=1
        )
        ham.calc(repeat=True)
        flag = ham.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Checks on bad data
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 420.37816376334473)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -38.04507418841196)
        # L239: median and MAD per period catch 3 more of the 104 planted spikes
        # (all 95 rejections are planted spikes), incl. the -11.8 one.
        self.assertEqual(baddata_stats.loc['count']['flag'], 95)
        self.assertEqual(baddata_stats.loc['min']['flag'], 2)
        self.assertEqual(baddata_stats.loc['max']['flag'], 2)
        self.assertEqual(baddata_stats.loc['count']['s_noise'], 95)

        # Checks on good data
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 33.72896422933141)
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], 5.049)
        self.assertEqual(gooddata_stats.loc['min']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['max']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['count']['s_noise'], 1393)

    def test_hampel_int_nighttime_float_daytime_threshold(self):
        """An int nighttime threshold used to make the threshold Series int64,
        which then rejected the float daytime value with a TypeError."""
        s = ed.load_exampledata_parquet()['Tair_f'].loc['2018-07']
        kwargs = dict(series=s, window_length=48 * 3, separate_day_night=True,
                      lat=46.81533, lon=9.85591, utc_offset=1)
        ham_int = HampelDaytimeNighttime(n_sigma_daytime=5.5, n_sigma_nighttime=4, **kwargs)
        ham_int.calc(repeat=False)
        ham_float = HampelDaytimeNighttime(n_sigma_daytime=5.5, n_sigma_nighttime=4.0, **kwargs)
        ham_float.calc(repeat=False)
        pd.testing.assert_series_equal(ham_int.get_flag(), ham_float.get_flag())

    def test_hampel_filter_daytime_nighttime_doublediff(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-12,
                                    factor_high=17,
                                    contamination=0.07,
                                    seed=42)  # Add impulse noise (spikes)

        # Checks on noise data, make sure we have outliers, i.e., greater or less than the specified limits
        self.assertGreater(s_noise.max(), 22)
        self.assertLess(s_noise.min(), 10)

        ham = HampelDaytimeNighttime(
            series=s_noise,
            n_sigma_daytime=100,
            n_sigma_nighttime=100,
            window_length=48,
            use_differencing=True,
            separate_day_night=True,
            showplot=False,
            verbose=False,
            lat=46.81533,
            lon=9.85591,
            utc_offset=1
        )
        ham.calc(repeat=True)
        flag = ham.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Checks on bad data
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 420.37816376334473)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -38.04507418841196)
        # L226: records removed by an earlier iteration end a run, so repeat=True
        # no longer takes the good records two steps from a spike pair.
        # L239: median and MAD per period (223 -> 225).
        # L255: edge tests with the central sign, differences inside one period
        # (225 -> 220: the same 89 of 104 spikes, 5 fewer good records).
        # 222 since the window spans a fixed time (see test_hampel_filter_basic).
        self.assertEqual(baddata_stats.loc['count']['flag'], 222)
        self.assertEqual(baddata_stats.loc['min']['flag'], 2)
        self.assertEqual(baddata_stats.loc['max']['flag'], 2)
        self.assertEqual(baddata_stats.loc['count']['s_noise'], 222)

        # Checks on good data
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        # L255: at n_sigma=100 one borderline spike (+34 degC) stays and another
        # (+19 degC) goes, so the largest kept value changed (was 51.98).
        # 65.29 since the window spans a fixed time: at n_sigma=100 with a one-day
        # window a borderline +40 degC spike now stays and two others go.
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 65.28931391600881)
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], -24.68608044400628)
        self.assertEqual(gooddata_stats.loc['min']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['max']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['count']['s_noise'], 1266)

    def test_hampel_filter_basic(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-12,
                                    factor_high=17,
                                    contamination=0.07,
                                    seed=42)  # Add impulse noise (spikes)

        # Checks on noise data, make sure we have outliers, i.e., greater or less than the specified limits
        self.assertGreater(s_noise.max(), 22)
        self.assertLess(s_noise.min(), 10)

        ham = HampelDaytimeNighttime(
            series=s_noise,
            n_sigma_daytime=5.5,
            n_sigma_nighttime=5.5,
            window_length=48,
            use_differencing=False,
            separate_day_night=False,
            showplot=False,
            verbose=False,
            lat=46.81533,
            lon=9.85591,
            utc_offset=1
        )
        ham.calc(repeat=True)
        flag = ham.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Checks on bad data
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 420.37816376334473)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -38.04507418841196)
        # 93 since the window spans a fixed time: in the later passes of repeat=True
        # the records removed before no longer widen it.
        self.assertEqual(baddata_stats.loc['count']['flag'], 93)
        self.assertEqual(baddata_stats.loc['min']['flag'], 2)
        self.assertEqual(baddata_stats.loc['max']['flag'], 2)
        self.assertEqual(baddata_stats.loc['count']['s_noise'], 93)

        # Checks on good data
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        # The +52 degC spike kept before is now removed (window of fixed time).
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 33.72896422933141)
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], -7.383053125047635)
        self.assertEqual(gooddata_stats.loc['min']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['max']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['count']['s_noise'], 1395)

    def test_zscore(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-15,
                                    factor_high=26,
                                    contamination=0.04,
                                    seed=42)  # Add impulse noise (spikes)

        # Checks on noise data, make sure we have outliers, i.e., greater or less than the specified limits
        self.assertGreater(s_noise.max(), 22)
        self.assertLess(s_noise.min(), 10)

        zsc = zScore(
            series=s_noise,
            thres_zscore=4,
            showplot=False,
            verbose=False)

        zsc.calc(repeat=True)
        flag = zsc.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Checks on bad data
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 623.9300725355847)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -51.46751403512717)
        self.assertEqual(baddata_stats.loc['count']['flag'], 57)
        self.assertEqual(baddata_stats.loc['max']['flag'], 2)
        self.assertEqual(baddata_stats.loc['count']['s_noise'], 57)

        # Checks on good data
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 25.723642479636727)
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], 1.187508723671586)
        self.assertEqual(gooddata_stats.loc['min']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['max']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['count']['s_noise'], 1431)

    def test_zscore_daytime_nighttime(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-19,
                                    factor_high=6,
                                    contamination=0.02,
                                    seed=42)  # Add impulse noise (spikes)

        # Checks on noise data, make sure we have outliers, i.e., greater or less than the specified limits
        self.assertGreater(s_noise.max(), 22)
        self.assertLess(s_noise.min(), 10)

        zdn = zScore(
            series=s_noise,
            separate_day_night=True,
            lat=46.81533,
            lon=9.85591,
            utc_offset=1,
            thres_zscore=4,
            showplot=False,
            verbose=False)

        zdn.calc(repeat=True)
        flag = zdn.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Checks on bad data
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 148.72806841344465)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -68.17770769831958)
        self.assertEqual(baddata_stats.loc['count']['flag'], 26)
        self.assertEqual(baddata_stats.loc['max']['flag'], 2)
        self.assertEqual(baddata_stats.loc['count']['s_noise'], 26)

        # Checks on good data
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 27.376145041037773)
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], 2.810267874163495)
        self.assertEqual(gooddata_stats.loc['min']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['max']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['count']['s_noise'], 1462)

    def test_lof_alldata(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-10,
                                    factor_high=3,
                                    contamination=0.04,
                                    seed=42)  # Add impulse noise (spikes)
        lofa = LocalOutlierFactorAllData(
            series=s_noise,
            n_neighbors=1200,
            contamination='auto',
            showplot=False,
            n_jobs=-1
        )
        lofa.calc(repeat=True)
        flag = lofa.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Checks on bad data
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 79.16756136930726)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -30.530597715816295)
        self.assertEqual(baddata_stats.loc['count']['flag'], 47)
        self.assertEqual(baddata_stats.loc['max']['flag'], 2)
        self.assertEqual(baddata_stats.loc['count']['s_noise'], 47)

        # Checks on good data
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 24.344)
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], 2.8838640536716156)
        self.assertEqual(gooddata_stats.loc['min']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['max']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['count']['s_noise'], 1441)

    def test_localsd_daytime_nighttime(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-11,
                                    factor_high=9,
                                    contamination=0.2,
                                    seed=42)  # Add impulse noise (spikes)
        lsd = LocalSD(
            series=s_noise,
            separate_day_night=True,
            n_sd_daytime=3,
            n_sd_nighttime=2,
            winsize_daytime=48 * 2,
            winsize_nighttime=48 * 1,
            constant_sd=False,
            lat=46.81533,
            lon=9.85591,
            utc_offset=1,
            showplot=False,
            verbose=False
        )
        lsd.calc(repeat=True)
        flag = lsd.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Get daytime and nighttime data
        checkdf['FLAG_DAYTIME'] = lsd.flag_daytime
        checkdf['FLAG_NIGHTTIME'] = lsd.flag_nighttime
        good_dt = checkdf.loc[(checkdf['FLAG_DAYTIME'] == 1) & (checkdf['flag'] == 0)].copy()
        bad_dt = checkdf.loc[(checkdf['FLAG_DAYTIME'] == 1) & (checkdf['flag'] == 2)].copy()
        good_nt = checkdf.loc[(checkdf['FLAG_NIGHTTIME'] == 1) & (checkdf['flag'] == 0)].copy()
        bad_nt = checkdf.loc[(checkdf['FLAG_NIGHTTIME'] == 1) & (checkdf['flag'] == 2)].copy()

        # Counts encode the potrad day/night split (ONEFlux/FLUXNET parity); the
        # twilight edges decide which set a record lands in, and the four counts
        # total 1488.
        # Checks on good data
        good_dt_stats = good_dt.describe()
        self.assertEqual(good_dt_stats.loc['max']['s_noise'], 31.87658379873561)
        self.assertEqual(good_dt_stats.loc['min']['s_noise'], 4.3238046734031155)
        self.assertEqual(good_dt_stats.loc['count']['s_noise'], 772)
        good_nt_stats = good_nt.describe()
        self.assertEqual(good_nt_stats.loc['max']['s_noise'], 17.073)
        self.assertEqual(good_nt_stats.loc['min']['s_noise'], 5.262)
        self.assertEqual(good_nt_stats.loc['count']['s_noise'], 377)

        # Checks on bad data
        bad_dt_stats = bad_dt.describe()
        self.assertEqual(bad_dt_stats.loc['max']['s_noise'], 231.78475439289213)
        self.assertEqual(bad_dt_stats.loc['min']['s_noise'], -38.52634400343396)
        self.assertEqual(bad_dt_stats.loc['count']['s_noise'], 167)
        bad_nt_stats = bad_nt.describe()
        self.assertEqual(bad_nt_stats.loc['max']['s_noise'], 224.8390630344748)
        self.assertEqual(bad_nt_stats.loc['min']['s_noise'], -36.84146979488223)
        self.assertEqual(bad_nt_stats.loc['count']['s_noise'], 172)

    def test_localsd_with_constantsd(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-11,
                                    factor_high=9,
                                    contamination=0.2,
                                    seed=42)  # Add impulse noise (spikes)
        lsd = LocalSD(series=s_noise,
                      n_sd=2,
                      winsize=48 * 10,
                      constant_sd=True,
                      showplot=False,
                      verbose=False)
        lsd.calc(repeat=True)
        flag = lsd.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Checks on bad data
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 231.78475439289213)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -38.52634400343396)
        self.assertEqual(baddata_stats.loc['count']['flag'], 715)
        self.assertEqual(baddata_stats.loc['max']['flag'], 2)
        self.assertEqual(baddata_stats.loc['count']['s_noise'], 715)

        # Checks on good data
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 16.276)
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], 6.315)
        self.assertEqual(gooddata_stats.loc['min']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['max']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['count']['s_noise'], 773)

    def test_localsd(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-10,
                                    factor_high=3,
                                    contamination=0.04,
                                    seed=42)  # Add impulse noise (spikes)
        lsd = LocalSD(series=s_noise,
                      n_sd=4,
                      winsize=48 * 10,
                      constant_sd=False,
                      showplot=False,
                      verbose=False)
        lsd.calc(repeat=True)
        flag = lsd.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Checks on bad data
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 79.16756136930726)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -30.530597715816295)
        self.assertEqual(baddata_stats.loc['count']['flag'], 44)
        self.assertEqual(baddata_stats.loc['max']['flag'], 2)
        self.assertEqual(baddata_stats.loc['count']['s_noise'], 44)

        # Checks on good data
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 31.43947292041035)
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], -2.1888477232075214)
        self.assertEqual(gooddata_stats.loc['min']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['max']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['count']['s_noise'], 1444)

    def test_localsd_values_exactly_on_the_limit_are_ok(self):
        # `ok` used strict comparisons while `rejected` did too, so a value
        # sitting exactly on a limit was in neither set. A constant series is
        # the float-exact case: sd = 0 puts both limits right on the data, so
        # every single record hit it and none was reported as ok.
        s = pd.Series(data=5.0, name='CONSTANT',
                      index=pd.date_range('2022-06-01', periods=96, freq='30min'))
        lsd = LocalSD(series=s, n_sd=4, winsize=10, showplot=False, verbose=False)
        ok, rejected, n_outliers, upper, lower = lsd._identify_outliers(
            s=s, winsize=10, n_sd=4, iteration=1)
        # The limits really are on the data, i.e. this is the boundary case.
        self.assertEqual(float(upper.iloc[10]), 5.0)
        self.assertEqual(float(lower.iloc[10]), 5.0)
        # ok and rejected must partition the series, no record in neither.
        self.assertEqual(len(rejected), 0)
        self.assertEqual(n_outliers, 0)
        self.assertEqual(len(ok), len(s))

    def test_zscore_increments(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-20,
                                    factor_high=5,
                                    contamination=0.04,
                                    seed=42)  # Add impulse noise (spikes)

        # Checks on noise data, make sure we have outliers, i.e., greater or less than the specified limits
        self.assertGreater(s_noise.max(), 22)
        self.assertLess(s_noise.min(), 10)

        zsi = zScoreIncrements(series=s_noise,
                               thres_zscore=4.5,
                               showplot=False,
                               verbose=False)

        zsi.calc(repeat=True)
        flag = zsi.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Checks on bad data
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 124.94945003274493)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -80.29042252645108)
        self.assertEqual(baddata_stats.loc['count']['flag'], 56)
        self.assertEqual(baddata_stats.loc['max']['flag'], 2)
        self.assertEqual(baddata_stats.loc['count']['s_noise'], 56)

        # Checks on good data
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 24.344)
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], 5.049)
        self.assertEqual(gooddata_stats.loc['min']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['max']['flag'], 0)
        self.assertEqual(gooddata_stats.loc['count']['s_noise'], 1432)

    @staticmethod
    def _incr_series():
        """Noise with a gap of ten records at positions 100-109."""
        rng = np.random.default_rng(0)
        idx = pd.date_range('2022-07-01', periods=480, freq='30min')
        s = pd.Series(rng.normal(0, 1, len(idx)), index=idx, name='x')
        s.iloc[100:110] = np.nan
        return s

    def test_zscore_increments_spike_at_run_edge(self):
        """A spike next to a gap or at a series end is flagged, as inside a run (L439)."""
        for label, pos in (('inside', 200), ('after gap', 110), ('before gap', 99),
                           ('series start', 0), ('series end', 479)):
            with self.subTest(label):
                s = self._incr_series()
                s.iloc[pos] += 80
                flag = zScoreIncrements(series=s, thres_zscore=4).run(repeat=True).get_flag()
                self.assertEqual(flag.iloc[pos], 2)
                self.assertEqual(int((flag == 2).sum()), 1)

    def test_zscore_increments_clean_record_at_run_edge_kept(self):
        """A clean record next to a gap stays 0, also when its neighbour is the spike."""
        s = self._incr_series()
        flag = zScoreIncrements(series=s, thres_zscore=4).run(repeat=True).get_flag()
        self.assertEqual(int((flag == 2).sum()), 0)
        for pos, spike in ((110, 111), (99, 98), (0, 1), (479, 478)):
            with self.subTest(edge=pos):
                s = self._incr_series()
                s.iloc[spike] += 80
                flag = zScoreIncrements(series=s, thres_zscore=4).run(repeat=True).get_flag()
                self.assertEqual(flag.iloc[spike], 2)
                self.assertEqual(flag.iloc[pos], 0)
                self.assertEqual(int((flag == 2).sum()), 1)

    def test_zscore_increments_short_runs_counted_untested(self):
        """Runs of one or two records cannot be tested: flag 0, and they are counted."""
        s = self._incr_series()
        s.iloc[[300, 303, 304]] += 80  # a run of one and a run of two
        s.iloc[[299, 301, 302, 305]] = np.nan
        zsi = zScoreIncrements(series=s, thres_zscore=4).run(repeat=True)
        flag = zsi.get_flag()
        self.assertTrue((flag.iloc[[300, 303, 304]] == 0).all())
        self.assertEqual(int(zsi._untested.sum()), 3)

    def test_absolute_limits(self):
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-20,
                                    factor_high=5,
                                    contamination=0.04,
                                    seed=42)  # Add impulse noise (spikes)

        # Checks on noise data, make sure we have outliers, i.e., greater or less than the specified limits
        self.assertGreater(s_noise.max(), 22)
        self.assertLess(s_noise.min(), 10)

        al = AbsoluteLimits(series=s_noise, minval=10, maxval=22)
        al.calc()
        flag = al.get_flag()
        frame = {'s_noise': s_noise, 'flag': flag}
        checkdf = pd.DataFrame.from_dict(frame)

        # Checks on bad data
        baddata_stats = checkdf.loc[checkdf.flag == 2].describe()
        self.assertEqual(baddata_stats.loc['max']['s_noise'], 124.94945003274493)
        self.assertEqual(baddata_stats.loc['min']['s_noise'], -80.29042252645108)

        # Checks on good data
        gooddata_stats = checkdf.loc[checkdf.flag == 0].describe()
        self.assertEqual(gooddata_stats.loc['min']['s_noise'], 10)
        self.assertEqual(gooddata_stats.loc['max']['s_noise'], 22)

    def test_absolute_limits_dt_nt(self):
        """Load EddyPro _fluxnet_ file"""
        df = ed.load_exampledata_parquet()
        s = df['Tair_f'].copy()
        s = s.loc[s.index.year == 2018].copy()
        s = s.loc[s.index.month == 7].copy()
        s_noise = add_impulse_noise(series=s,
                                    factor_low=-20,
                                    factor_high=5,
                                    contamination=0.08,
                                    seed=42)  # Add impulse noise (spikes)

        # Checks on noise data, make sure we have outliers, i.e., greater or less than the specified limits
        self.assertGreater(s_noise.max(), 22)
        self.assertLess(s_noise.min(), 10)

        daytime_minmax = [4.0, 25.0]
        nighttime_minmax = [-5.0, 10.0]
        al = AbsoluteLimitsDaytimeNighttime(
            series=s_noise,
            lat=46.81533,
            lon=9.85591,
            utc_offset=1,
            minval_daytime=daytime_minmax[0],
            maxval_daytime=daytime_minmax[1],
            minval_nighttime=nighttime_minmax[0],
            maxval_nighttime=nighttime_minmax[1],
        )
        al.calc(repeat=False)
        flag = al.get_flag()
        frame = {'s': s, 's_noise': s_noise, 'flag': flag, 'is_daytime': al.is_daytime.astype(int),
                 'is_nighttime': al.is_nighttime.astype(int)}
        checkdf = pd.DataFrame.from_dict(frame)

        nt_min_s = checkdf.loc[checkdf['is_nighttime'] == 1]['s'].min()
        nt_max_s = checkdf.loc[checkdf['is_nighttime'] == 1]['s'].max()
        dt_min_s = checkdf.loc[checkdf['is_daytime'] == 1]['s'].min()
        dt_max_s = checkdf.loc[checkdf['is_daytime'] == 1]['s'].max()

        nt_min_s_noise = checkdf.loc[checkdf['is_nighttime'] == 1]['s_noise'].min()
        nt_max_s_noise = checkdf.loc[checkdf['is_nighttime'] == 1]['s_noise'].max()
        dt_min_s_noise = checkdf.loc[checkdf['is_daytime'] == 1]['s_noise'].min()
        dt_max_s_noise = checkdf.loc[checkdf['is_daytime'] == 1]['s_noise'].max()

        # Check if we have indeed spike outliers, required for next assertions
        self.assertLess(nt_min_s_noise, nt_min_s)
        self.assertLess(dt_min_s_noise, dt_min_s)
        self.assertGreater(nt_max_s_noise, nt_max_s)
        self.assertGreater(dt_max_s_noise, dt_max_s)

        # Collect good daytime data and make sure their min and max values are within the limits
        gooddata_dt = checkdf.loc[(checkdf['flag'] == 0) & (checkdf['is_daytime'] == 1)].copy()
        gooddata_dt_stats = gooddata_dt.describe()
        self.assertGreaterEqual(gooddata_dt_stats.loc['min']['s_noise'], daytime_minmax[0])
        self.assertLessEqual(gooddata_dt_stats.loc['max']['s_noise'], daytime_minmax[1])

        # Collect good nighttime data and make sure their min and max values are within the limits
        gooddata_nt = checkdf.loc[(checkdf['flag'] == 0) & (checkdf['is_nighttime'] == 1)].copy()
        gooddata_nt_stats = gooddata_nt.describe()
        self.assertGreaterEqual(gooddata_nt_stats.loc['min']['s_noise'], nighttime_minmax[0])
        self.assertLessEqual(gooddata_nt_stats.loc['max']['s_noise'], nighttime_minmax[1])


class TestVerboseStatistics(unittest.TestCase):
    """verbose=True must print the per-iteration statistics the docstrings promise.
    They go through detail(), which prints from VERBOSE_DEBUG, while verbose=True
    maps to VERBOSE_PROGRESS - so the statistics used to be unreachable."""

    def _series(self):
        idx = pd.date_range('2020-05-01', periods=500, freq='1min', name='TIMESTAMP_MIDDLE')
        rng = np.random.default_rng(3)
        s = pd.Series(20 + rng.normal(0, 0.05, len(idx)), index=idx, name='SWC')
        s.iloc[250] = 40.0
        return s

    def _run(self, verbose):
        from contextlib import redirect_stdout
        from io import StringIO
        from diive.preprocessing.outlier_detection.hampel import Hampel

        buf = StringIO()
        with redirect_stdout(buf):
            ham = Hampel(series=self._series(), lat=47.478333, lon=8.364389, utc_offset=1,
                         window_length=60, n_sigma=8, use_differencing=True,
                         separate_day_night=False, showplot=False, verbose=verbose)
            ham.calc(repeat=False)
        return buf.getvalue()

    def test_verbose_true_prints_outlier_counts(self):
        self.assertIn('Outliers', self._run(verbose=True))

    def test_verbose_false_stays_quiet(self):
        self.assertNotIn('Outliers', self._run(verbose=False))


class TestDaytimeNighttimeNames(unittest.TestCase):
    """The *DaytimeNighttime names must do what they say.

    They used to be plain aliases for their base class, so
    LocalOutlierFactorDaytimeNighttime was the same object as
    LocalOutlierFactorAllData -- two names meaning opposite things -- and
    both ran on the whole series.
    """

    @staticmethod
    def _diel_series(periods: int = 48 * 120):
        idx = pd.date_range('2024-06-01', periods=periods, freq='30min')
        hours = idx.hour + idx.minute / 60
        rng = np.random.default_rng(0)
        return pd.Series(12 * np.sin((hours - 6) / 24 * 2 * np.pi) + 8
                         + rng.normal(0, 1.5, periods), index=idx, name='TA')

    COORDS = dict(lat=46.815333, lon=9.855972, utc_offset=1)

    def test_lof_daytime_nighttime_is_not_alldata(self):
        from diive.preprocessing.outlier_detection import (
            LocalOutlierFactorAllData, LocalOutlierFactorDaytimeNighttime)
        self.assertIsNot(LocalOutlierFactorDaytimeNighttime, LocalOutlierFactorAllData)

        s = self._diel_series()

        def n_flagged(cls):
            d = cls(series=s.copy(), n_neighbors=20, contamination=0.01, **self.COORDS)
            d.calc(repeat=False)
            return int((d.overall_flag == 2).sum())

        # Separating changes the neighbourhoods, so the two must disagree.
        self.assertNotEqual(n_flagged(LocalOutlierFactorDaytimeNighttime),
                            n_flagged(LocalOutlierFactorAllData))

    def test_absolutelimits_daytime_nighttime_applies_per_period_limits(self):
        s = self._diel_series(periods=48 * 10)

        # Per-period overrides are the intended usage.
        al = AbsoluteLimitsDaytimeNighttime(series=s.copy(),
                                            minval_daytime=4.0, maxval_daytime=25.0,
                                            minval_nighttime=-5.0, maxval_nighttime=10.0,
                                            **self.COORDS)
        al.calc(repeat=False)
        self.assertGreater(int((al.overall_flag == 2).sum()), 0)

        # minval/maxval alone cover both periods, per the shared day/night
        # convention. AbsoluteLimits is pointwise, so equal limits on both sides
        # must give exactly the same flags as not separating at all.
        split = AbsoluteLimitsDaytimeNighttime(series=s.copy(), minval=-5, maxval=25, **self.COORDS)
        split.calc(repeat=False)
        whole = AbsoluteLimits(series=s.copy(), minval=-5, maxval=25, separate_day_night=False)
        whole.calc(repeat=False)
        self.assertEqual(int((split.overall_flag == 2).sum()),
                         int((whole.overall_flag == 2).sum()))

        # The removed pair name reports its replacement.
        with self.assertRaises(TypeError) as ctx:
            AbsoluteLimitsDaytimeNighttime(series=s.copy(), daytime_minmax=[4.0, 25.0],
                                           nighttime_minmax=[-5.0, 10.0], **self.COORDS)
        self.assertIn('minval_daytime', str(ctx.exception))


class TestRenamedParamsRejected(unittest.TestCase):
    """Removed parameter names must name their replacement.

    Detectors take **legacy purely so a pre-unification call gets a useful
    message. If that regressed, the old name would land in **kwargs and be
    ignored, silently running with the wrong settings.
    """

    @staticmethod
    def _series(n: int = 200):
        idx = pd.date_range('2024-06-01', periods=n, freq='30min')
        return pd.Series(np.arange(float(n)), index=idx, name='TA')

    COORDS = dict(lat=46.8, lon=9.8, utc_offset=1)

    def test_old_switch_name_names_its_replacement(self):
        from diive.preprocessing.outlier_detection import LocalSD, LocalOutlierFactor
        for cls, extra in ((zScore, {}), (LocalSD, {}), (LocalOutlierFactor, {}),
                           (AbsoluteLimits, dict(minval=0, maxval=1))):
            with self.subTest(cls=getattr(cls, '__name__', str(cls))):
                with self.assertRaises(TypeError) as ctx:
                    cls(series=self._series(), separate_daytime_nighttime=True,
                        **self.COORDS, **extra)
                msg = str(ctx.exception)
                self.assertIn('separate_daytime_nighttime', msg)
                self.assertIn('separate_day_night', msg)

    def test_old_hampel_short_names_rejected(self):
        with self.assertRaises(TypeError) as ctx:
            HampelDaytimeNighttime(series=self._series(), n_sigma_dt=5, **self.COORDS)
        self.assertIn('n_sigma_daytime', str(ctx.exception))

    def test_localsd_rejects_the_old_list_form(self):
        from diive.preprocessing.outlier_detection import LocalSD
        # n_sd kept its name and only stopped accepting a list, so no name-based
        # check can catch this; it needs its own type guard.
        with self.assertRaises(TypeError) as ctx:
            LocalSD(series=self._series(), n_sd=[4, 7], separate_day_night=True, **self.COORDS)
        msg = str(ctx.exception)
        self.assertIn('n_sd_daytime', msg)
        self.assertIn('n_sd_nighttime', msg)

    def test_a_plain_typo_still_raises_normally(self):
        # **legacy must not become a silent catch-all for misspellings.
        with self.assertRaises(TypeError) as ctx:
            zScore(series=self._series(), thres_zscoer=4)
        self.assertIn('unexpected keyword argument', str(ctx.exception))


class TestStepwiseOutlierDetection(unittest.TestCase):
    COORDS = dict(site_lat=47.286417, site_lon=7.733750, utc_offset=1)

    def _sod(self, n=500):
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        index = pd.date_range('2022-06-01 00:15', periods=n, freq='30min', name='TIMESTAMP_MIDDLE')
        values = 10 + np.random.default_rng(1).normal(0, 1, n)
        values[20] = 100
        df = pd.DataFrame({'TA': values}, index=index)
        return StepwiseOutlierDetection(dfin=df, col='TA', **self.COORDS)

    def test_addflag_twice_is_a_noop(self):
        sod = self._sod()
        sod.flag_outliers_abslim_test(minval=0, maxval=50)
        sod.addflag()
        sod.addflag()
        self.assertEqual(list(sod.flags.columns), ['FLAG_TA_OUTLIER_ABSLIM_TEST'])
        # A re-run is still added under a new name.
        sod.flag_outliers_abslim_test(minval=0, maxval=40)
        sod.addflag()
        self.assertEqual(len(sod.flags.columns), 2)

    def test_lof_auto_neighbors_below_200_records(self):
        sod = self._sod(n=150)
        sod.flag_outliers_lof_test(repeat=False)
        self.assertEqual(len(sod.last_flag), 150)

    def test_rebase_series_keeps_committed_removals(self):
        sod = self._sod()
        sod.flag_outliers_abslim_test(minval=0, maxval=50)
        sod.addflag()
        corrected = sod.series_hires_orig.clip(upper=12).rename('corrected')
        sod.rebase_series(corrected)
        cleaned = sod.series_hires_cleaned
        self.assertEqual(cleaned.name, 'TA')
        self.assertTrue(np.isnan(cleaned.iloc[20]))
        self.assertEqual(cleaned.isna().sum(), 1)
        self.assertLessEqual(cleaned.max(), 12)

    def test_zscore_per_period_threshold_is_passed_through(self):
        sod = self._sod()
        sod.flag_outliers_zscore_test(thres_zscore=100, thres_zscore_daytime=2,
                                      separate_day_night=True, repeat=False)
        n_default = int((sod.last_flag == 2).sum())
        sod.flag_outliers_zscore_test(thres_zscore=100, separate_day_night=True, repeat=False)
        self.assertGreater(n_default, int((sod.last_flag == 2).sum()))

    def test_night_flag_replaces_potential_radiation(self):
        """With ``night``, every day/night test uses it, not its own potential radiation."""
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        sod = self._sod()
        # Same flag as potential radiation gives: identical results.
        from diive.preprocessing.outlier_detection.common import create_daytime_nighttime_flags
        _, potential, _, _ = create_daytime_nighttime_flags(
            sod.series_hires_cleaned.index, lat=self.COORDS['site_lat'], lon=self.COORDS['site_lon'],
            utc_offset=self.COORDS['utc_offset'])
        given = StepwiseOutlierDetection(dfin=sod.dfin.assign(NIGHTTIME=potential), col='TA',
                                         night='NIGHTTIME', **self.COORDS)
        for detector in (sod, given):
            detector.flag_outliers_zscore_test(thres_zscore=2, separate_day_night=True, repeat=False)
        pd.testing.assert_series_equal(sod.last_flag, given.last_flag)
        # All night: the strict nighttime limits apply to every record.
        night = StepwiseOutlierDetection(dfin=sod.dfin.assign(NIGHTTIME=1), col='TA', night='NIGHTTIME',
                                         **self.COORDS)
        for test in ('abslim', 'hampel'):
            if test == 'abslim':
                night.flag_outliers_abslim_test(separate_day_night=True, minval_daytime=-1e9,
                                                maxval_daytime=1e9, minval_nighttime=0,
                                                maxval_nighttime=11)
            else:
                night.flag_outliers_hampel_test(window_length=48, n_sigma_daytime=1e9,
                                                n_sigma_nighttime=1, separate_day_night=True,
                                                repeat=False)
            self.assertTrue(night.last_flag.eq(2).any(), test)
        night.flag_outliers_abslim_test(separate_day_night=True, minval_daytime=-1e9,
                                        maxval_daytime=1e9, minval_nighttime=0, maxval_nighttime=11)
        values = night.series_hires_cleaned
        self.assertTrue(night.last_flag[values > 11].eq(2).all())

    def test_night_flag_must_cover_every_record(self):
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        sod = self._sod()
        night = pd.Series(1.0, index=sod.dfin.index).iloc[:-5]
        sod = StepwiseOutlierDetection(dfin=sod.dfin, col='TA', night=night, **self.COORDS)
        with self.assertRaisesRegex(ValueError, "night has no value for 5"):
            sod.flag_outliers_zscore_test(thres_zscore=2, separate_day_night=True, repeat=False)

    def test_overview_counts_each_removal_once(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        sod = self._sod()
        sod.flag_outliers_abslim_test(minval=0, maxval=50)  # removes the spike at record 20
        sod.addflag()
        sod.flag_outliers_abslim_test(minval=0, maxval=12)  # removes the high tail of the rest
        sod.addflag()
        n_second = int((sod.flags.iloc[:, 1] == 2).sum())
        fig = sod.showplot_overview(showplot=False)
        try:
            labels = fig.axes[0].get_legend_handles_labels()[1]
            # The spike counts for the first test only, the second test for what it removed.
            self.assertEqual(labels[1], "Absolute limits 1 (1, 0.2 %)")
            self.assertTrue(labels[2].startswith(f"Absolute limits 2 ({n_second:,},"))
            self.assertTrue(labels[0].startswith(f"kept ({500 - 1 - n_second:,},"))
        finally:
            plt.close(fig)


class TestTimeSpanWindows(unittest.TestCase):
    """A rolling window given as a time span must flag exactly what the
    equivalent record count flags. 10-minute and 1-minute data convert the same
    span to different counts, which a unit mix-up would not survive."""

    COORDS = dict(lat=47.478333, lon=8.364389, utc_offset=1)

    @staticmethod
    def _spiky(freq: str, days: int = 3) -> pd.Series:
        idx = pd.date_range('2022-06-01', periods=int(pd.Timedelta(f'{days}D') / pd.Timedelta(freq)),
                            freq=freq, name='TIMESTAMP_MIDDLE')
        rng = np.random.default_rng(7)
        values = 15 + 5 * np.sin(np.arange(len(idx)) * 2 * np.pi / (len(idx) / days))
        values = values + rng.normal(0, 0.3, len(idx))
        values[rng.choice(len(idx), 20, replace=False)] += rng.choice([-1, 1], 20) * 15
        return pd.Series(values, index=idx, name='TA')

    def _assert_same_flags(self, make, span: str, records: int, attr: str):
        """`make(window)` builds a detector; span and records must agree."""
        by_span = make(span)
        by_records = make(records)
        self.assertEqual(getattr(by_span, attr), records)
        by_span.calc(repeat=False)
        by_records.calc(repeat=False)
        self.assertGreater(int((by_records.overall_flag == 2).sum()), 0)
        pd.testing.assert_series_equal(by_span.overall_flag, by_records.overall_flag)

    def test_hampel(self):
        from diive.preprocessing.outlier_detection.hampel import Hampel
        for freq, records in [('10min', 72), ('1min', 720)]:
            for separate in (False, True):
                with self.subTest(freq=freq, separate_day_night=separate):
                    s = self._spiky(freq)
                    self._assert_same_flags(
                        lambda w: Hampel(series=s, window_length=w, separate_day_night=separate,
                                         **self.COORDS),
                        span='12h', records=records, attr='window_length')

    def test_localsd(self):
        for freq, records in [('10min', 72), ('1min', 720)]:
            s = self._spiky(freq)
            with self.subTest(freq=freq):
                self._assert_same_flags(lambda w: LocalSD(series=s, n_sd=3, winsize=w),
                                        span='12h', records=records, attr='winsize')
            with self.subTest(freq=freq, period='nighttime override'):
                # Day/night subsets have no regular frequency, so the per-period
                # span is converted from the full series.
                self._assert_same_flags(
                    lambda w: LocalSD(series=s, n_sd=3, winsize=records * 2, winsize_nighttime=w,
                                      separate_day_night=True, **self.COORDS),
                    span='12h', records=records, attr='winsize_nighttime')

    def test_zscore_rolling(self):
        for freq, records in [('10min', 72), ('1min', 720)]:
            with self.subTest(freq=freq):
                s = self._spiky(freq)
                self._assert_same_flags(lambda w: zScoreRolling(series=s, thres_zscore=3, winsize=w),
                                        span='12h', records=records, attr='winsize')

    def test_span_not_a_multiple_of_the_frequency_raises(self):
        from diive.preprocessing.outlier_detection.hampel import Hampel
        s = self._spiky('10min')
        for make in (lambda: Hampel(series=s, window_length='25min', separate_day_night=False),
                     lambda: LocalSD(series=s, winsize='25min'),
                     lambda: LocalSD(series=s, winsize=72, winsize_daytime='25min'),
                     lambda: zScoreRolling(series=s, winsize='25min')):
            with self.assertRaisesRegex(ValueError, 'whole multiple'):
                make()

    def test_zscore_rolling_minimum_applies_to_converted_span(self):
        with self.assertRaisesRegex(ValueError, 'at least 3 records'):
            zScoreRolling(series=self._spiky('10min'), winsize='20min')

    def test_index_without_fixed_frequency_raises(self):
        from diive.preprocessing.outlier_detection.common import window_to_records
        irregular = pd.Series(0.0, index=pd.DatetimeIndex(
            ['2022-06-01 00:00', '2022-06-01 00:07', '2022-06-01 00:30', '2022-06-01 01:10']))
        with self.assertRaisesRegex(ValueError, 'no regular frequency'):
            window_to_records('1h', irregular)
        # A calendar frequency survives FlagBase but has no fixed duration.
        monthly = pd.Series(np.arange(24, dtype=float),
                            index=pd.date_range('2020-01-01', periods=24, freq='MS'))
        with self.assertRaisesRegex(ValueError, 'calendar frequency'):
            LocalSD(series=monthly, winsize='90D')

    def test_int_windows_pass_through_unchanged(self):
        from diive.preprocessing.outlier_detection.common import window_to_records
        s = self._spiky('10min')
        self.assertEqual(window_to_records(37, s), 37)
        self.assertIsNone(window_to_records(None, s))
        self.assertEqual(LocalSD(series=s).winsize, int(len(s) / 20))

    def test_stepwise_wrappers_pass_the_span_through(self):
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        s = self._spiky('10min')
        sod = StepwiseOutlierDetection(dfin=s.to_frame(), col='TA', site_lat=self.COORDS['lat'],
                                       site_lon=self.COORDS['lon'], utc_offset=1)
        results = {}
        for window in ('12h', 72):
            sod.flag_outliers_hampel_test(window_length=window, separate_day_night=False, repeat=False)
            hampel = sod.last_flag
            sod.flag_outliers_localsd_test(n_sd=3, winsize=window, repeat=False)
            localsd = sod.last_flag
            sod.flag_outliers_zscore_rolling_test(thres_zscore=3, winsize=window, repeat=False)
            results[window] = (hampel, localsd, sod.last_flag)
        for by_span, by_records in zip(results['12h'], results[72]):
            pd.testing.assert_series_equal(by_span, by_records)


class TestRepeatStops(unittest.TestCase):
    """Repeated runs must stop, and LOF must default to one pass.

    L316: AbsoluteLimits day/night tested the input series on every pass, so
    repeat=True found the same outliers forever. L317: LocalOutlierFactor
    repeated by default, and every pass flagged the contamination fraction of
    the remaining records again.
    """

    COORDS = dict(lat=46.815333, lon=9.855972, utc_offset=1)
    MAX_PASSES = 5

    @staticmethod
    def _diel_series(periods: int = 48 * 10):
        idx = pd.date_range('2024-06-01', periods=periods, freq='30min')
        hours = idx.hour + idx.minute / 60
        rng = np.random.default_rng(0)
        return pd.Series(12 * np.sin((hours - 6) / 24 * 2 * np.pi) + 8
                         + rng.normal(0, 1.5, periods), index=idx, name='TA')

    def _calc_capped(self, detector, repeat):
        """Run calc, failing the test instead of hanging when it does not stop."""
        passes = []

        def cb(iteration, n_outliers, filteredseries):
            passes.append(n_outliers)
            if iteration > self.MAX_PASSES:
                raise RuntimeError(f"no convergence, outliers per pass: {passes}")

        detector.calc(repeat=repeat, progress_callback=cb)
        return passes

    def test_absolutelimits_daytime_nighttime_repeat_stops(self):
        s = self._diel_series()
        kw = dict(minval_daytime=4.0, maxval_daytime=20.0,
                  minval_nighttime=-2.0, maxval_nighttime=10.0, **self.COORDS)
        once = AbsoluteLimits(series=s.copy(), **kw)
        self._calc_capped(once, repeat=False)
        repeated = AbsoluteLimits(series=s.copy(), **kw)
        passes = self._calc_capped(repeated, repeat=True)

        n_once = int((once.overall_flag == 2).sum())
        self.assertGreater(n_once, 0)
        # Fixed limits: the second pass on the cleaned series finds nothing.
        self.assertEqual(passes, [n_once, 0])
        pd.testing.assert_series_equal(repeated.overall_flag, once.overall_flag)
        pd.testing.assert_series_equal(repeated.filteredseries, once.filteredseries,
                                       check_names=False)

    def test_absolutelimits_global_unchanged_by_repeat(self):
        s = self._diel_series()
        once = AbsoluteLimits(series=s.copy(), minval=-2.0, maxval=18.0)
        self._calc_capped(once, repeat=False)
        repeated = AbsoluteLimits(series=s.copy(), minval=-2.0, maxval=18.0)
        passes = self._calc_capped(repeated, repeat=True)
        self.assertEqual(len(passes), 1)
        self.assertGreater(int((once.overall_flag == 2).sum()), 0)
        pd.testing.assert_series_equal(repeated.overall_flag, once.overall_flag)

    def test_lof_default_is_one_pass(self):
        import inspect
        from diive.preprocessing.outlier_detection.lof import LocalOutlierFactor
        self.assertIs(inspect.signature(LocalOutlierFactor.calc).parameters['repeat'].default,
                      False)
        s = self._diel_series()
        lof = LocalOutlierFactor(series=s.copy(), n_neighbors=20, contamination=0.01)
        passes = []
        lof.run(progress_callback=lambda i, n, fs: passes.append(n))
        self.assertEqual(len(passes), 1)
        single = LocalOutlierFactor(series=s.copy(), n_neighbors=20, contamination=0.01)
        single.calc(repeat=False)
        pd.testing.assert_series_equal(lof.overall_flag, single.overall_flag)
        # About 1 % of the records, not most of the series.
        self.assertLess(int((lof.overall_flag == 2).sum()), 0.02 * s.count())

    def test_lof_codegen_keeps_repeat(self):
        from diive.preprocessing.outlier_detection.codegen import (
            absolutelimits_to_code, lof_to_code)
        # Generated code must run what the GUI ran, whatever the calc default.
        self.assertIn(").run()", lof_to_code({}, repeat=False))
        self.assertIn(").run(repeat=True)", lof_to_code({}, repeat=True))
        self.assertIn(").run()", absolutelimits_to_code({}, repeat=False))
        self.assertIn(").run(repeat=True)", absolutelimits_to_code({}, repeat=True))


class TestLOFTooFewValues(unittest.TestCase):
    """L354: LocalOutlierFactor raised a scikit-learn ValueError on an all-NaN
    series, and with separate_day_night=True on a period without values. Records
    with n_neighbors values or fewer are now left untested with a warning."""

    COORDS = dict(lat=46.815333, lon=9.855972, utc_offset=1)

    @staticmethod
    def _series():
        idx = pd.date_range('2024-06-01 00:15', periods=48 * 5, freq='30min')
        rng = np.random.default_rng(0)
        return pd.Series(rng.normal(0, 1, len(idx)), index=idx, name='X')

    def _run(self, s, **kwargs):
        from diive.core.utils.console import console
        from diive.preprocessing.outlier_detection.lof import LocalOutlierFactor
        with console.capture() as cap:
            lof = LocalOutlierFactor(series=s, n_neighbors=20, contamination=0.01,
                                     verbose=True, **kwargs).run()
        # Join the lines the console wrapped.
        return lof, ' '.join(cap.get().split())

    def test_all_nan(self):
        s = self._series() * np.nan
        for kwargs in ({}, dict(separate_day_night=True, **self.COORDS)):
            lof, out = self._run(s.copy(), **kwargs)
            self.assertEqual(int(lof.overall_flag.notna().sum()), 0)
            self.assertEqual(int(lof.filteredseries.count()), 0)
            self.assertIn('did not test', out)

    def test_fewer_values_than_n_neighbors(self):
        s = self._series() * np.nan
        s.iloc[20:25] = [1.0, 2.0, 3.0, 4.0, 50.0]
        lof, out = self._run(s.copy())
        self.assertEqual(int((lof.overall_flag == 2).sum()), 0)
        self.assertEqual(int((lof.overall_flag == 0).sum()), 5)
        pd.testing.assert_series_equal(lof.filteredseries, s, check_names=False, check_freq=False)
        self.assertIn('did not test all records', out)
        self.assertIn('5 value(s)', out)

    def test_daytime_without_values(self):
        from diive.preprocessing.outlier_detection.common import create_daytime_nighttime_flags
        s = self._series()
        s.iloc[100] = 30.0
        _, _, is_daytime, is_nighttime = create_daytime_nighttime_flags(
            timestamp_index=s.index, **self.COORDS)
        s[is_daytime] = np.nan
        lof, out = self._run(s.copy(), separate_day_night=True, **self.COORDS)
        self.assertEqual(int(lof.overall_flag[is_daytime].notna().sum()), 0)
        # The nighttime records are still tested.
        self.assertEqual(int(lof.overall_flag[is_nighttime].notna().sum()), int(s.count()))
        self.assertEqual(lof.overall_flag.iloc[100], 2)
        self.assertIn('did not test the daytime records', out)
        self.assertNotIn('nighttime records', out)


class TestOffGridRecords(unittest.TestCase):
    """L330: a detector gave a series without a frequency one with asfreq, which
    starts the grid at the first record. One stray first record moved the grid
    and every other record was lost without a message."""

    def setUp(self):
        from diive.core.utils.console import get_verbosity, set_verbosity, VERBOSE_PROGRESS
        self._saved = get_verbosity()
        set_verbosity(VERBOSE_PROGRESS)

    def tearDown(self):
        from diive.core.utils.console import set_verbosity
        set_verbosity(self._saved)

    def test_stray_first_record_keeps_others_and_warns(self):
        from diive.core.utils.console import console
        idx = pd.date_range('2022-06-01 00:30', periods=1440, freq='30min')
        idx = pd.DatetimeIndex([pd.Timestamp('2022-06-01 00:00:01')]).append(idx).rename('TIMESTAMP_END')
        s = pd.Series(np.random.default_rng(1).normal(size=len(idx)), index=idx, name='X')
        with console.capture() as cap:
            z = zScore(series=s, thres_zscore=4, verbose=False)
            z.calc(repeat=False)
        self.assertEqual(z.series.index.freqstr, '30min')
        self.assertEqual(z.series.index[0], pd.Timestamp('2022-06-01 00:30'))
        pd.testing.assert_series_equal(z.series, s.iloc[1:], check_freq=False)
        self.assertEqual(int(z.overall_flag.notna().sum()), 1440)
        self.assertIn('1 records are not on the 30min time grid', cap.get())


class TestNegativeNighttime(unittest.TestCase):
    """Nighttime values below -z uncertainties are removed; nothing else is."""
    COORDS = dict(lat=47.286417, lon=7.733750, utc_offset=1)

    def _series(self):
        from diive.preprocessing.outlier_detection.common import create_daytime_nighttime_flags
        index = pd.date_range('2022-06-01 00:15', periods=48 * 10, freq='30min', name='TIMESTAMP_MIDDLE')
        _, _, is_day, is_night = create_daytime_nighttime_flags(index, **self.COORDS)
        values = pd.Series(3.0, index=index, name='NEE')
        night_ix, day_ix = index[is_night.to_numpy()], index[is_day.to_numpy()]
        values[night_ix[10]] = -5.0   # 5 sigma below zero: removed
        values[night_ix[20]] = -1.0   # within 2 sigma: kept
        values[day_ix[5]] = -30.0     # daytime: never tested
        return values, pd.Series(1.0, index=index), night_ix, day_ix

    def test_only_nighttime_values_below_the_limit_are_removed(self):
        from diive.preprocessing.outlier_detection import NegativeNighttime
        values, sigma, night_ix, day_ix = self._series()
        t = NegativeNighttime(series=values, uncertainty=sigma, z=2, **self.COORDS).run()
        rejected = t.overall_flag[t.overall_flag == 2].index
        self.assertEqual(list(rejected), [night_ix[10]])
        self.assertEqual(t.overall_flag[night_ix[20]], 0)
        self.assertEqual(t.overall_flag[day_ix[5]], 0)

    def test_noise_alone_explains_almost_nothing_far_above_the_limit(self):
        """With a level of 3 and sigma 1, noise reaches -2 sigma with probability Phi(-5)."""
        from diive.preprocessing.outlier_detection import NegativeNighttime
        values, sigma, night_ix, _ = self._series()
        t = NegativeNighttime(series=values, uncertainty=sigma, z=2, **self.COORDS).run()
        self.assertLess(t.expected_noise['records'], 0.01)
        self.assertLessEqual(t.expected_noise['sum'], 0)

    def test_stepwise_detector_adds_the_flag(self):
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        values, sigma, night_ix, _ = self._series()
        sod = StepwiseOutlierDetection(dfin=values.to_frame(), col='NEE', site_lat=self.COORDS['lat'],
                                       site_lon=self.COORDS['lon'], utc_offset=1)
        sod.flag_outliers_negative_night_test(uncertainty=sigma, z=2)
        sod.addflag()
        self.assertEqual(list(sod.flags.columns), ['FLAG_NEE_OUTLIER_NEGNIGHT_TEST'])
        self.assertTrue(np.isnan(sod.series_hires_cleaned[night_ix[10]]))

    def test_nighttime_threshold_reaches_the_test(self):
        """With a threshold above any potential radiation every record is nighttime."""
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        values, sigma, _, _ = self._series()
        values[:] = -5.0
        removed = {}
        for threshold in (20, 5000):
            sod = StepwiseOutlierDetection(dfin=values.to_frame(), col='NEE', site_lat=self.COORDS['lat'],
                                           site_lon=self.COORDS['lon'], utc_offset=1,
                                           nighttime_threshold=threshold)
            sod.flag_outliers_negative_night_test(uncertainty=sigma, z=2)
            sod.addflag()
            removed[threshold] = int(sod.series_hires_cleaned.isna().sum())
        self.assertLess(removed[20], len(values))
        self.assertEqual(removed[5000], len(values))

    def test_expected_bias_once_gaps_are_filled(self):
        """Filling a noise removal with its level R raises a sum by R minus the removed value."""
        from scipy.stats import norm
        from diive.preprocessing.outlier_detection import NegativeNighttime
        values, sigma, _, _ = self._series()
        values[:] = 0.5
        t = NegativeNighttime(series=values, uncertainty=sigma, z=2, **self.COORDS).run()
        df = t._night_frame()
        p = norm.cdf(-2 - df['level'] / df['sigma'])
        e = t.expected_noise
        self.assertGreater(e['bias'], 0)
        self.assertAlmostEqual(e['bias'], float((p * df['level']).sum()) - e['sum'], places=9)

    def test_uncertainty_follows_the_series_timestamps(self):
        """L415: with an END index the detector moves the series to the middle. The uncertainty,
        as a column name or a Series of the same frame, must move with it."""
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        values, sigma, night_ix, _ = self._series()
        df = pd.DataFrame({'NEE': values, 'UNC': sigma})
        df.index = (df.index + pd.Timedelta('15min')).rename('TIMESTAMP_END')
        for uncertainty in ('UNC', df['UNC']):
            sod = StepwiseOutlierDetection(dfin=df, col='NEE', site_lat=self.COORDS['lat'],
                                           site_lon=self.COORDS['lon'], utc_offset=1)
            self.assertEqual(sod.series_hires_cleaned.index.name, 'TIMESTAMP_MIDDLE')
            sod.flag_outliers_negative_night_test(uncertainty=uncertainty, z=2)
            self.assertEqual(list(sod.last_flag[sod.last_flag == 2].index), [night_ix[10]])

    def test_warns_when_most_nights_have_no_uncertainty(self):
        """L415: an uncertainty on other timestamps matches no record. That is shown even
        with verbose=False, because the test then removes nothing."""
        from diive.core.utils.console import console, get_verbosity, set_verbosity, VERBOSE_PROGRESS
        from diive.preprocessing.outlier_detection import NegativeNighttime
        values, sigma, _, _ = self._series()
        shifted = sigma.copy()
        shifted.index = shifted.index + pd.Timedelta('15min')
        saved = get_verbosity()
        set_verbosity(VERBOSE_PROGRESS)
        try:
            with console.capture() as cap:
                t = NegativeNighttime(series=values, uncertainty=shifted, z=2, **self.COORDS).run()
        finally:
            set_verbosity(saved)
        n_night = int(t.is_nighttime.sum())
        self.assertFalse((t.overall_flag == 2).any())
        self.assertIn(f"{n_night:,} of {n_night:,} nighttime records", ' '.join(cap.get().split()))

    def test_counts_nights_without_uncertainty(self):
        """L423: a few nights without uncertainty keep flag 0, their number is reported."""
        from diive.core.utils.console import console
        from diive.preprocessing.outlier_detection import NegativeNighttime
        values, sigma, night_ix, _ = self._series()
        sigma[night_ix[:3]] = np.nan
        with console.capture() as cap:
            t = NegativeNighttime(series=values, uncertainty=sigma, z=2, verbose=True,
                                  **self.COORDS).run()
        self.assertEqual(int((t.overall_flag == 2).sum()), 1)
        self.assertIn(f"3 of {len(night_ix):,} nighttime records", ' '.join(cap.get().split()))

    def test_plot_without_any_uncertainty(self):
        """L421: the figure drew limits from an empty frame and raised."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from diive.preprocessing.outlier_detection import NegativeNighttime
        values, sigma, _, _ = self._series()
        t = NegativeNighttime(series=values, uncertainty=sigma * np.nan, z=2, showplot=True,
                              **self.COORDS).run()
        self.assertFalse((t.overall_flag == 2).any())
        self.assertIsNotNone(t.fig)
        plt.close(t.fig)


class TestNegativeNights(unittest.TestCase):
    """All records of a night shifted below zero are removed; noisy nights and daytime are not."""
    COORDS = dict(lat=47.286417, lon=7.733750, utc_offset=1)

    def _series(self):
        from diive.preprocessing.outlier_detection.common import create_daytime_nighttime_flags
        from diive.preprocessing.outlier_detection.negativenights import night_of
        index = pd.date_range('2022-11-01 00:15', periods=48 * 10, freq='30min', name='TIMESTAMP_MIDDLE')
        _, _, is_day, is_night = create_daytime_nighttime_flags(index, **self.COORDS)
        rng = np.random.default_rng(3)
        values = pd.Series(2.0 + rng.normal(0, 1, len(index)), index=index, name='NEE')
        nights = night_of(index)
        shifted = is_night.to_numpy() & np.asarray(nights == pd.Timestamp('2022-11-04'))
        values[shifted] = -1.5 + rng.normal(0, 1, int(shifted.sum()))   # a whole night shifted below zero
        single = index[is_night.to_numpy() & np.asarray(nights == pd.Timestamp('2022-11-06'))][5]
        values[single] = -5.0                                         # one low value in a normal night
        day = index[is_day.to_numpy()][3]
        values[day] = -30.0                                           # daytime: never tested
        return values, pd.Series(1.0, index=index), index[shifted], single, day

    def test_only_the_shifted_night_is_removed(self):
        from diive.preprocessing.outlier_detection import NegativeNights
        values, sigma, shifted, single, day = self._series()
        t = NegativeNights(series=values, uncertainty=sigma, z=2, **self.COORDS).run()
        rejected = t.overall_flag[t.overall_flag == 2].index
        self.assertEqual(list(rejected), list(shifted))
        self.assertEqual(t.overall_flag[single], 0)
        self.assertEqual(t.overall_flag[day], 0)
        self.assertEqual(int(t.nights['removed'].sum()), 1)

    def test_systematic_uncertainty_widens_the_limit(self):
        from diive.preprocessing.outlier_detection import NegativeNights
        values, sigma, shifted, _, _ = self._series()
        t0 = NegativeNights(series=values, uncertainty=sigma, z=2, **self.COORDS).run()
        t1 = NegativeNights(series=values, uncertainty=sigma, z=2, systematic=1.0, **self.COORDS).run()
        tested = t0.nights['tested']
        expected = np.sqrt(t0.nights.loc[tested, 'se'] ** 2 + 1.0)
        np.testing.assert_allclose(t1.nights.loc[tested, 'se'], expected)
        # The shifted night (median about -1.5) lies within 2 x sqrt(se^2 + 1) of zero: kept.
        self.assertFalse((t1.overall_flag == 2).any())
        with self.assertRaises(ValueError):
            NegativeNights(series=values, uncertainty=sigma, systematic=-1, **self.COORDS)

    def test_short_nights_are_not_tested(self):
        from diive.preprocessing.outlier_detection import NegativeNights
        values, sigma, shifted, _, _ = self._series()
        values[shifted[3:]] = np.nan   # three values left in the shifted night
        t = NegativeNights(series=values, uncertainty=sigma, z=2, min_records=6, **self.COORDS).run()
        self.assertFalse((t.overall_flag == 2).any())

    def test_warns_when_most_nights_have_no_uncertainty(self):
        """L440: an uncertainty on other timestamps matches no record, so no night was
        tested and the flags were all 0 without a word, even with verbose=False."""
        from diive.core.utils.console import console, get_verbosity, set_verbosity, VERBOSE_PROGRESS
        from diive.preprocessing.outlier_detection import NegativeNights
        values, sigma, _, _, _ = self._series()
        shifted = sigma.copy()
        shifted.index = shifted.index + pd.Timedelta('15min')
        saved = get_verbosity()
        set_verbosity(VERBOSE_PROGRESS)
        try:
            with console.capture() as cap:
                t = NegativeNights(series=values, uncertainty=shifted, z=2, **self.COORDS).run()
        finally:
            set_verbosity(saved)
        n = int((t.nights['records'] >= t.min_records).sum())
        self.assertGreater(n, 0)
        self.assertFalse((t.overall_flag == 2).any())
        self.assertIn(f"{n:,} of {n:,} nights", ' '.join(cap.get().split()))

    def test_counts_nights_without_uncertainty(self):
        """A single night without uncertainty is reported only with verbose=True."""
        from diive.core.utils.console import console
        from diive.preprocessing.outlier_detection import NegativeNights
        from diive.preprocessing.outlier_detection.negativenights import night_of
        values, sigma, shifted, _, _ = self._series()
        sigma[night_of(sigma.index) == pd.Timestamp('2022-11-06')] = np.nan
        for verbose in (False, True):
            with console.capture() as cap:
                t = NegativeNights(series=values, uncertainty=sigma, z=2, verbose=verbose,
                                   **self.COORDS).run()
            self.assertEqual(list(t.overall_flag[t.overall_flag == 2].index), list(shifted))
            n = int((t.nights['records'] >= t.min_records).sum())
            self.assertEqual(f"1 of {n:,} nights" in ' '.join(cap.get().split()), verbose)

    def test_stepwise_detector_adds_the_flag(self):
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        values, sigma, shifted, _, _ = self._series()
        sod = StepwiseOutlierDetection(dfin=values.to_frame(), col='NEE', site_lat=self.COORDS['lat'],
                                       site_lon=self.COORDS['lon'], utc_offset=1)
        sod.flag_outliers_negative_nights_test(uncertainty=sigma, z=2)
        sod.addflag()
        self.assertEqual(list(sod.flags.columns), ['FLAG_NEE_OUTLIER_NEGNIGHTS_TEST'])
        self.assertTrue(sod.series_hires_cleaned[shifted].isna().all())

    def test_plot(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from diive.preprocessing.outlier_detection import NegativeNights
        values, sigma, _, _, _ = self._series()
        for unc in (sigma, sigma * np.nan):
            t = NegativeNights(series=values, uncertainty=unc, z=2, showplot=True, **self.COORDS).run()
            self.assertIsNotNone(t.fig)
            plt.close(t.fig)


class TestHampelTimeOfDay(unittest.TestCase):
    """by_time_of_day=True judges a value against the same time of day."""

    @staticmethod
    def _series():
        # 30 days with a daily cycle of +-20 around zero and noise of 1. At 06:15 the
        # cycle is near zero; a value of -20 there is a noon value at the wrong time.
        rng = np.random.default_rng(4)
        index = pd.date_range('2022-07-01 00:15', periods=48 * 30, freq='30min', name='TIMESTAMP_MIDDLE')
        hours = index.hour + index.minute / 60
        s = pd.Series(20 * np.sin(2 * np.pi * (hours - 6) / 24) + rng.normal(0, 1, len(index)),
                      index=index, name='NEE')
        spike = pd.Timestamp('2022-07-15 06:15')
        s[spike] = -20.0
        return s, spike

    def test_finds_a_value_at_the_wrong_time_of_day(self):
        from diive.preprocessing.outlier_detection.hampel import Hampel
        s, spike = self._series()
        kw = dict(series=s, window_length='13D', use_differencing=False, separate_day_night=False)
        plain = Hampel(**kw).run()
        self.assertEqual(plain.overall_flag[spike], 0)  # the daily cycle widens the band
        tod = Hampel(**kw, by_time_of_day=True).run()
        self.assertEqual(list(tod.overall_flag[tod.overall_flag == 2].index), [spike])

    def test_neighbouring_slots_cross_midnight(self):
        """The 00:15 slot also uses 23:45 of the day before."""
        from diive.preprocessing.outlier_detection.hampel import Hampel
        s, _ = self._series()
        h = Hampel(series=s, window_length='13D', use_differencing=False, separate_day_night=False,
                   by_time_of_day=True)
        median, _ = h._time_of_day_median_mad(s)
        t = pd.Timestamp('2022-07-15 00:15')
        same = s[(s.index.normalize() >= t.normalize() - pd.Timedelta('6D'))
                 & (s.index.normalize() <= t.normalize() + pd.Timedelta('6D'))]
        slot = same.index.hour * 2 + same.index.minute // 30
        window = same[slot.isin([0, 1])]
        before = s[(s.index.hour == 23) & (s.index.minute == 45)
                   & (s.index.normalize() >= t.normalize() - pd.Timedelta('7D'))
                   & (s.index.normalize() <= t.normalize() + pd.Timedelta('5D'))]
        self.assertAlmostEqual(median[t], float(pd.concat([window, before]).median()), places=12)

    def test_too_few_records_are_not_tested(self):
        """L423: records with too few values in their window keep flag 0 and are counted."""
        from diive.core.utils.console import console
        from diive.preprocessing.outlier_detection.hampel import Hampel
        s, spike = self._series()
        # Every fourth day: at most 4 days x 3 slots = 12 values in a 13-day window.
        s = s[(s.index.normalize() - s.index[0].normalize()).days % 4 == 2]
        self.assertIn(spike, s.index)
        with console.capture() as cap:
            h = Hampel(series=s, window_length='13D', use_differencing=False, separate_day_night=False,
                       by_time_of_day=True, min_records=13, verbose=True).run()
        self.assertFalse((h.overall_flag == 2).any())
        self.assertIn(f"{int(s.notna().sum())} record(s) were not tested", ' '.join(cap.get().split()))

    def test_window_that_can_never_hold_min_records(self):
        """L423: a window that can never hold min_records values would test nothing."""
        from diive.preprocessing.outlier_detection.hampel import Hampel
        s, _ = self._series()
        kw = dict(series=s, use_differencing=False, separate_day_night=False, by_time_of_day=True)
        with self.assertRaises(ValueError):
            Hampel(**kw, window_length='13D', min_records=40)  # at most 39 in the window
        with self.assertRaises(ValueError):
            Hampel(**kw, window_length='3D')  # 9 values, min_records 10
        Hampel(**kw, window_length='13D', min_records=39)

    def test_all_nan_series(self):
        """L420: as in the default mode, an all-NaN series gives NaN flags, no error."""
        from diive.preprocessing.outlier_detection.hampel import Hampel
        s, _ = self._series()
        h = Hampel(series=s * np.nan, window_length='13D', use_differencing=False,
                   separate_day_night=False, by_time_of_day=True).run(repeat=False)
        self.assertTrue(h.overall_flag.isna().all())

    def test_invalid_settings(self):
        from diive.preprocessing.outlier_detection.hampel import Hampel
        s, _ = self._series()
        with self.assertRaises(ValueError):
            Hampel(series=s, by_time_of_day=True, use_differencing=True, separate_day_night=False)
        with self.assertRaises(ValueError):
            Hampel(series=s, window_length='36h', by_time_of_day=True, use_differencing=False,
                   separate_day_night=False)

    def test_stepwise_detector_passes_it_on(self):
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        s, spike = self._series()
        sod = StepwiseOutlierDetection(dfin=s.to_frame(), col='NEE', site_lat=47.48, site_lon=8.36,
                                       utc_offset=1)
        sod.flag_outliers_hampel_test(window_length='13D', use_differencing=False, by_time_of_day=True)
        sod.addflag()
        self.assertTrue(np.isnan(sod.series_hires_cleaned[spike]))
        self.assertEqual(int(sod.series_hires_cleaned.isna().sum()), 1)


class TestHampelWindowSpan(unittest.TestCase):
    """The Hampel window spans a fixed time, so a long gap does not widen it."""

    def test_window_does_not_reach_across_a_long_gap(self):
        from diive.preprocessing.outlier_detection.hampel import Hampel
        rng = np.random.default_rng(1)
        index = pd.date_range('2020-01-01 00:15', periods=48 * 120, freq='30min')
        s = pd.Series(rng.normal(0, 1, len(index)), index=index, name='x')
        s.iloc[48 * 30:48 * 90] = np.nan  # 60-day gap
        s.iloc[48 * 90:] += 10            # different level after it
        ham = Hampel(series=s, window_length='13D', separate_day_night=False, use_differencing=False)
        self.assertEqual(ham._window_span, pd.Timedelta('13D'))
        median, _ = ham._rolling_median_mad(s.dropna())
        # Next to the gap the median comes from records on its own side only.
        self.assertGreater(median[index[48 * 90]], 9)
        self.assertLess(median[index[48 * 30 - 1]], 1)

    def test_same_flags_as_a_record_count_on_complete_data(self):
        from diive.preprocessing.outlier_detection.hampel import Hampel
        rng = np.random.default_rng(2)
        index = pd.date_range('2020-01-01 00:15', periods=48 * 60, freq='30min')
        s = pd.Series(rng.normal(0, 1, len(index)), index=index, name='x')
        s.iloc[::97] += 15
        flags = []
        for span in (True, False):
            ham = Hampel(series=s, window_length=48 * 13, separate_day_night=False)
            if not span:
                ham._window_span = None
            ham.calc(repeat=False)
            flags.append(ham.overall_flag)
        pd.testing.assert_series_equal(flags[0], flags[1])


class TestHighestQualityFluxWindow(unittest.TestCase):
    """L414: the automatic Hampel window of analyze_highest_quality_flux."""

    def test_window_holds_one_percent_of_the_valid_records_on_sparse_data(self):
        """Hampel applies the window as a time span on the full grid. A window of 1 % of the
        valid records spanned a much shorter time on sparse data, so it must be 1 % of the grid."""
        from diive.flux.lowres.hqflux import analyze_highest_quality_flux
        rng = np.random.default_rng(7)
        index = pd.date_range('2022-05-01 00:15', periods=48 * 120, freq='30min', name='TIMESTAMP_MIDDLE')
        flux = pd.Series(rng.normal(0, 1, len(index)), index=index, name='FC')
        # A third of the records, in runs of 6, as after a strict quality filter.
        flux = flux[(np.arange(len(index)) // 6) % 3 == 0]
        _, summary = analyze_highest_quality_flux(flux, lat=47.21, lon=8.41, utc_offset=1,
                                                  showplot=False, return_summary=True)
        self.assertAlmostEqual(summary['window_length'], len(index) / 100, delta=1)


class TestMixedResolutionWarning(unittest.TestCase):
    """Tests that use neighbouring records warn when the records mix time resolutions.

    FlagBase puts the records on one grid at the finest resolution, so a 30-min
    record between 10-min records has no neighbours there and is not tested.
    """

    @staticmethod
    def _messages(make) -> list:
        from diive.core.utils import console as console_module

        class Lines:
            def __init__(self):
                self.lines = []

            def print(self, *args, **kwargs):
                self.lines.append(' '.join(str(a) for a in args))

            def log(self, *args, **kwargs):
                self.print(*args)

        out = Lines()
        console = console_module.console
        console.add_mirror(out)
        try:
            make()
        finally:
            console.remove_mirror(out)
        return [line for line in out.lines if 'mix time resolutions' in line]

    @staticmethod
    def _mixed():
        rng = np.random.default_rng(0)
        coarse = pd.date_range('2022-07-01', periods=200, freq='30min')
        fine = pd.date_range(coarse[-1] + pd.Timedelta('10min'), periods=600, freq='10min')
        return pd.Series(rng.normal(0, 1, 800), index=coarse.append(fine), name='x')

    @staticmethod
    def _gappy():
        """One resolution with NaN gaps and removed timestamps."""
        rng = np.random.default_rng(0)
        s = pd.Series(rng.normal(0, 1, 800), index=pd.date_range('2022-07-01', periods=800, freq='30min'),
                      name='x')
        s.iloc[100:110] = np.nan
        s.iloc[300:301] = np.nan
        return s.drop(s.index[500:540])

    TESTS = {
        'zScoreIncrements': lambda s: zScoreIncrements(series=s),
        'LocalSD': lambda s: LocalSD(series=s, winsize=10),
        'zScoreRolling': lambda s: zScoreRolling(series=s, winsize=10),
        'Hampel': lambda s: Hampel(series=s, window_length=10, separate_day_night=False),
    }

    def test_neighbour_tests_warn_on_mixed_resolutions(self):
        for name, make in self.TESTS.items():
            with self.subTest(test=name):
                messages = self._messages(lambda: make(self._mixed()))
                self.assertEqual(len(messages), 1)
                self.assertIn('30min (200 records), 10min (600 records)', messages[0])

    def test_no_warning_for_one_resolution_with_gaps(self):
        for name, make in self.TESTS.items():
            with self.subTest(test=name):
                self.assertEqual(self._messages(lambda: make(self._gappy())), [])

    def test_global_test_does_not_warn(self):
        self.assertEqual(self._messages(lambda: zScore(series=self._mixed())), [])

    def test_stepwise_warns_on_regularised_mixed_data(self):
        """StepwiseOutlierDetection puts the records on the grid first. The empty
        slots must not hide the mixed resolutions."""
        from diive.preprocessing.outlier_detection import StepwiseOutlierDetection
        s = self._mixed().rename_axis('TIMESTAMP_MIDDLE')
        sod = StepwiseOutlierDetection(dfin=s.to_frame(), col='x', site_lat=46.8, site_lon=9.9, utc_offset=1)
        messages = self._messages(lambda: sod.flag_outliers_increments_zcore_test(thres_zscore=4))
        self.assertEqual(len(messages), 1)
