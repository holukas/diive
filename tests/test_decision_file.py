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


if __name__ == '__main__':
    unittest.main()
