"""Figures in the run report of ``run_site`` and ``diive fluxchain run``."""
import base64
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use('Agg')

SITE = """
[site]
id = "CH-AWS"
lat = 46.583056
lon = 9.790639
utc_offset = 1

[input]
files = ["{pattern}"]
filetype = "EDDYPRO-FLUXNET-CSV-30MIN"

[input.derived]
VPD_kPa = {{ from = "VPD_EP", factor = 0.1 }}

[init]
nighttime_threshold = 20

[flux.FC]
ustar_thresholds = [0.1]
ustar_labels = ["CUT_50"]
gapfill_main = "mds"
gapfill_rf = false
mds_swin = "SW_IN_1_1_1"
mds_ta = "TA_1_1_1"
mds_vpd = "VPD_kPa"
"""


class TestReportFigures(unittest.TestCase):
    """One run with figures, shared by the tests."""

    @classmethod
    def setUpClass(cls):
        from diive.configs.exampledata import DIR_PATH
        from diive.flux.postprocessingchain import run_site
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        pattern = (Path(DIR_PATH) / 'exampledata_EDDYPRO-FLUXNET-CSV-30MIN_CH-AWS_*.csv').as_posix()
        cls.site = cls.tmp / 'CH-AWS.toml'
        cls.site.write_text(SITE.format(pattern=pattern), encoding='utf-8')
        cls.folder = run_site(cls.site)
        cls.pngs = sorted((cls.folder / 'figures').glob('*.png'))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_figures_saved(self):
        import matplotlib.pyplot as plt
        names = [p.name for p in self.pngs]
        self.assertIn('FC_cumulative.png', names)
        # One u* scenario and one method: the range has no sources to compare
        self.assertFalse(any('_budget_' in n for n in names), names)
        for p in self.pngs:
            self.assertEqual(p.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
        self.assertEqual(plt.get_fignums(), [])  # every figure closed

    def test_markdown_links_figures(self):
        md = (self.folder / 'report.md').read_text(encoding='utf-8')
        for p in self.pngs:
            self.assertIn(f"](figures/{p.name})", md)

    def test_html_embeds_figures(self):
        page = (self.folder / 'report.html').read_text(encoding='utf-8')
        self.assertEqual(page.count('<img src="data:image/png;base64,'), len(self.pngs))
        self.assertNotIn('src="figures/', page)
        cumulative = base64.b64encode((self.folder / 'figures' / 'FC_cumulative.png')
                                      .read_bytes()).decode('ascii')
        self.assertIn(cumulative, page)

    def test_cli_no_figures(self):
        from diive.cli import main
        out = self.tmp / 'nofig.diive'
        self.assertEqual(main(['fluxchain', 'run', str(self.site), '--out', str(out), '--no-figures']), 0)
        self.assertFalse((out / 'figures').exists())
        self.assertNotIn('![', (out / 'report.md').read_text(encoding='utf-8'))
        self.assertNotIn('<img', (out / 'report.html').read_text(encoding='utf-8'))


class TestImageBlock(unittest.TestCase):
    """The image block in both report formats, without a run."""

    def test_render(self):
        from diive.flux.postprocessingchain.site import _to_html, _to_markdown
        blocks = [('h1', 'x'), ('image', ('A <caption>', 'figures/FC_cumulative.png'))]
        self.assertIn('![A <caption>](figures/FC_cumulative.png)', _to_markdown(blocks))
        page = _to_html(blocks, 'x')  # no result folder: the image is linked
        self.assertIn('<img src="figures/FC_cumulative.png" alt="A &lt;caption&gt;">', page)
        self.assertIn('<figcaption>A &lt;caption&gt;</figcaption>', page)


if __name__ == '__main__':
    unittest.main()
