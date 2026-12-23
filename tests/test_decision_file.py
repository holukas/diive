"""Tests for the changes of a decision file that keep its text
(diive/preprocessing/decisions.py: add_decision, remove_decision).

Run: pytest tests/test_decision_file.py -v
"""
import tempfile
import unittest
from pathlib import Path

from diive.flux.postprocessingchain.sitetemplate import DECISIONS_TEMPLATE
from diive.preprocessing.decisions import Decision, DecisionLog, add_decision, remove_decision


class TestDecisionFile(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / 'decisions.toml'

    def tearDown(self):
        self._tmp.cleanup()

    def test_add_keeps_comments(self):
        self.path.write_text(DECISIONS_TEMPLATE, encoding='utf-8')
        log = add_decision(self.path, 'FC', 'remove', '2024-07-03', '2024-07-04',
                           'window dirty', author='XY', decided='2024-07-10')
        log = add_decision(self.path, 'FC', 'set_value', '2024-07-05 10:00',
                           '2024-07-05 12:00', 'a "quoted" reason', value=1.5)
        text = self.path.read_text(encoding='utf-8')
        self.assertTrue(text.startswith(DECISIONS_TEMPLATE))
        self.assertEqual(DecisionLog.read(self.path), log)
        self.assertEqual(len(log.decisions), 2)
        self.assertEqual(log.decisions[1].value, 1.5)
        self.assertEqual(log.decisions[0].decided, '2024-07-10')

    def test_add_makes_missing_file(self):
        log = add_decision(self.path, 'LE', 'remove', '2024-07-03', '2024-07-03', 'r')
        self.assertTrue(self.path.is_file())
        self.assertEqual(DecisionLog.read(self.path), log)

    def test_add_refuses_invalid(self):
        self.path.write_text(DECISIONS_TEMPLATE, encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'reason is required'):
            add_decision(self.path, 'FC', 'remove', '2024-07-03', '2024-07-04', '  ')
        with self.assertRaisesRegex(ValueError, 'after end'):
            add_decision(self.path, 'FC', 'remove', '2024-07-05', '2024-07-04', 'r')
        self.assertEqual(self.path.read_text(encoding='utf-8'), DECISIONS_TEMPLATE)

    def test_remove_keeps_other_lines(self):
        text = ("utc_offset = 1\n\n# first\n[[decision]]\nvariable = \"FC\"\naction = \"remove\"\n"
                "start = 2024-07-03\nend = 2024-07-04\nreason = \"a\"\n\n"
                "# about the second\n[[decision]]\nvariable = \"FC\"\naction = \"remove\"\n"
                "start = 2024-07-06\nend = 2024-07-06\nreason = \"b\"\n\n"
                "[[decision]]\nvariable = \"LE\"\naction = \"remove\"\n"
                "start = 2024-07-08\nend = 2024-07-08\nreason = \"c\"\n")
        self.path.write_text(text, encoding='utf-8')
        log = remove_decision(self.path, 0)
        self.assertEqual([d.reason for d in log.decisions], ['b', 'c'])
        new = self.path.read_text(encoding='utf-8')
        # The comment of the removed table stays, the comment of the next table too
        self.assertIn('# first\n# about the second\n[[decision]]', new)
        self.assertTrue(new.startswith('utc_offset = 1\n'))
        self.assertEqual(DecisionLog.read(self.path), log)
        log = remove_decision(self.path, 1)
        self.assertEqual([d.reason for d in log.decisions], ['b'])
        self.assertEqual(DecisionLog.read(self.path), log)
        with self.assertRaises(IndexError):
            remove_decision(self.path, 5)

    def test_log_remove_and_overlaps(self):
        log = DecisionLog().add('FC', 'remove', '2024-07-03', '2024-07-04', 'a') \
            .add('FC', 'remove', '2024-07-06', '2024-07-06', 'b')
        self.assertEqual([d.reason for d in log.remove(0).decisions], ['b'])
        self.assertEqual(len(log.decisions), 2)
        with self.assertRaises(IndexError):
            log.remove(2)
        d = Decision('FC', 'remove', '2024-07-03', '2024-07-04', 'a')
        # A bare end date includes the whole day
        self.assertTrue(d.overlaps('2024-07-04 23:00', '2024-07-05'))
        self.assertTrue(d.overlaps('2024-07-01', '2024-07-03'))
        self.assertFalse(d.overlaps('2024-07-05', '2024-07-06'))
        self.assertFalse(d.overlaps('2024-07-01', '2024-07-02 23:59'))


class TestSelectedPeriod(unittest.TestCase):
    """Period of a decision from a selection in a plot."""

    def test_records_between_the_limits(self):
        import pandas as pd
        from diive.preprocessing.decisions import Decision, selected_period
        for name, first in (('TIMESTAMP_MIDDLE', '2024-07-01 00:15'), ('TIMESTAMP_END', '2024-07-01 00:30')):
            index = pd.date_range(first, periods=48 * 5, freq='30min', name=name)
            middle = pd.date_range('2024-07-01 00:15', periods=48 * 5, freq='30min')
            for lo, hi in (('2024-07-02 10:20', '2024-07-03 04:50'),
                           ('2024-07-02 10:10', '2024-07-02 11:01'),
                           ('2024-06-28 10:10', '2024-07-02 11:01'),
                           ('2024-07-04 10:10', '2024-07-09 11:01')):
                start, end = selected_period(index, lo, hi)
                mask = Decision('FC', 'remove', start, end, 'test').mask(index)
                expected = (middle >= pd.Timestamp(lo)) & (middle <= pd.Timestamp(hi))
                self.assertEqual(mask.tolist(), expected.tolist(), (name, lo, hi, start, end))

    def test_text(self):
        import pandas as pd
        from diive.preprocessing.decisions import selected_period
        index = pd.date_range('2024-07-01 00:15', periods=48 * 5, freq='30min')
        self.assertEqual(selected_period(index, '2024-07-02 00:05', '2024-07-03 23:50'),
                         ('2024-07-02', '2024-07-03'))
        self.assertEqual(selected_period(index, '2024-07-02 10:12', '2024-07-02 10:14'),
                         ('2024-07-02 10:00', '2024-07-02 10:30'))  # one record
        self.assertEqual(selected_period(index, '2025-01-01', '2025-01-02'),
                         ('2024-07-05 23:30', '2024-07-06 00:00'))  # after the data


class TestEnsureDecisionFile(unittest.TestCase):

    def test_new_and_named_file(self):
        import tempfile
        from pathlib import Path
        from diive.flux.postprocessingchain import read_site_file
        from diive.flux.postprocessingchain.site import ensure_decision_file
        from diive.preprocessing.decisions import DecisionLog
        from test_stepwise_run import SITE
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / 'site.toml'
            site.write_text(SITE.format(pattern='x.csv'), encoding='utf-8')
            path = ensure_decision_file(site)
            self.assertEqual(path, Path(tmp).resolve() / 'decisions.toml')
            self.assertEqual(read_site_file(site).decisions, path)
            self.assertEqual(DecisionLog.read(path).decisions, ())
            path.write_text('# mine\n', encoding='utf-8')
            self.assertEqual(ensure_decision_file(site), path)
            self.assertEqual(path.read_text(encoding='utf-8'), '# mine\n')


if __name__ == '__main__':
    unittest.main()
