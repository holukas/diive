"""setting_defaults: the value run_chain uses for a FluxConfig setting that is not set."""
import unittest

from diive.flux.postprocessingchain.settingdefaults import setting_defaults


class TestSettingDefaults(unittest.TestCase):

    def test_hampel_defaults(self):
        out = setting_defaults({'outlier_window_length': None, 'outlier_sigma_daytime': None,
                                'outlier_sigma_nighttime': None})
        self.assertEqual(out['outlier_window_length'], '624 records (13 days of 30-min data)')
        self.assertEqual(out['outlier_sigma_daytime'], '5.5')
        self.assertEqual(out['outlier_sigma_nighttime'], '5.5')

    def test_set_values_have_no_default(self):
        out = setting_defaults({'outlier_sigma_daytime': 4.0, 'outlier_sigma_nighttime': None})
        self.assertEqual(list(out), ['outlier_sigma_nighttime'])

    def test_defaults_that_depend_on_other_settings(self):
        out = setting_defaults({'fluxcol': 'FC', 'storage_col': None,
                                'ustar_bootstrap_detection_mode': 'reddyproc',
                                'ustar_bootstrap_n_iter': None})
        self.assertEqual(out['storage_col'], 'SC_SINGLE')
        self.assertEqual(out['ustar_bootstrap_n_iter'], '200 per year')
        # Without the flux or the mode there is no default to show.
        out = setting_defaults({'storage_col': None, 'ustar_bootstrap_n_iter': None})
        self.assertEqual(out, {})

    def test_storage_outlier_screen(self):
        for fluxcol, text in (('FC', 'true'), ('LE', 'false'), ('FCH4', 'false')):
            out = setting_defaults({'fluxcol': fluxcol, 'screen_storage_outliers': None})
            self.assertEqual(out, {'screen_storage_outliers': text})

    def test_column_without_default(self):
        self.assertEqual(setting_defaults({'ustar_swin_col': None}), {})


if __name__ == '__main__':
    unittest.main()
