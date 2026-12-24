"""Tests that the files of a result folder have no user name and no full paths of the computer
(core/utils/paths.py), and that diive still finds the files."""
import json
import shutil
import unittest
from pathlib import Path
from unittest import mock

from test_chain_safety import _SiteCase

from diive.core.utils.paths import (expand_home, file_names, hide_home, names_in_folder,
                                    read_stored_path, stored_path)


class TestPaths(unittest.TestCase):

    def test_hide_and_expand_home(self):
        home = str(Path.home())
        for text in (f'{home}/a.csv', f'files = ["{home}/a b.csv"]', f"Error in '{home}/x'"):
            hidden = hide_home(text)
            self.assertNotIn(Path.home().name, hidden)
            self.assertEqual(expand_home(hidden), text)
        double = json.dumps(home)  # C:\\Users\\name
        self.assertEqual(hide_home(double), '"~"')
        self.assertEqual(hide_home(f'{home}2/a.csv'), f'{home}2/a.csv')  # another user
        self.assertEqual(expand_home('about ~5 m, a~/b'), 'about ~5 m, a~/b')

    def test_stored_path(self):
        out = Path.home() / 'x' / 'CH-AWS.diive'
        for path, text in ((out.parent / 'CH-AWS.toml', '../CH-AWS.toml'),
                           (Path.home() / 'y' / 's.toml', '~/y/s.toml')):
            self.assertEqual(stored_path(path, out), text)
            self.assertEqual(Path(read_stored_path(text, out)), path.resolve())
        self.assertEqual(read_stored_path(str(out), out), str(out))  # of an older version

    def test_names(self):
        paths = [r'C:\data\2023\flux.csv', r'C:\data\2024\flux.csv', '/m/meteo.csv']
        self.assertEqual(file_names(paths), ['2023/flux.csv', '2024/flux.csv', 'meteo.csv'])
        base = Path.home() / 'site'
        self.assertEqual(names_in_folder([base / 'data' / 'a.csv', base.parent / 'b.csv', 'c/d.csv'],
                                         base), ['data/a.csv', 'b.csv', 'c/d.csv'])


class TestResultFolder(_SiteCase):

    def setUp(self):
        super().setUp()
        # The home folder is above the site, as on a computer of a user
        self.home = self.tmp / 'users' / 'jane.doe'
        self.tmp = self.home / 'sites' / 'aws'
        (self.home / 'raw').mkdir(parents=True)
        self.tmp.mkdir(parents=True)
        shutil.copyfile(self.csv, self.home / 'raw' / 'aws.csv')
        self.text = self.text.replace(self.csv.as_posix(),
                                      (self.home / 'raw' / 'aws.csv').as_posix())
        patch = mock.patch.object(Path, 'home', classmethod(lambda cls: self.home))
        patch.start()
        self.addCleanup(patch.stop)

    def _check_clean(self, folder):
        files = [p for p in folder.rglob('*') if p.is_file()]
        self.assertGreater(len(files), 8)
        for path in files:
            self.assertNotIn(b'jane.doe', path.read_bytes(), path.name)

    def test_no_user_name_and_the_viewer_finds_the_site_file(self):
        from diive.flux.postprocessingchain.resultview import check_site, load_flux, read_result
        folder = self._run('run.diive')
        self._check_clean(folder)
        report = (folder / 'report.md').read_text(encoding='utf-8')
        self.assertIn('| Site file | CH-AWS.toml |', report)
        self.assertIn('- `aws.csv`', report)
        result = read_result(folder)
        self.assertEqual(Path(result.site_file), (self.tmp / 'CH-AWS.toml').resolve())
        flux = result.fluxes['FC']
        check = check_site(result, flux, load_flux(flux))
        self.assertEqual((check.changed, check.problem), ({}, None))
        # The copy of the site file runs too
        shutil.copyfile(folder / 'site.toml', self.tmp / 'copy.toml')
        code, text = self._cli('check', self.tmp / 'copy.toml')
        self.assertEqual(code, 0, text)

    def test_old_result_folder(self):
        """A folder with full paths: the next run writes it again, without a changed input."""
        folder = self._run('run.diive', until='L3.1')
        full = str(self.home / 'raw' / 'aws.csv')
        for name, change in (
                ('record.json', lambda d: d['FC']['inputs'][0].update(path=full)),
                ('project.json', lambda d: d['extras']['diive_run'].update(
                    site_file=str(self.tmp / 'CH-AWS.toml')))):
            data = json.loads((folder / name).read_text(encoding='utf-8'))
            change(data)
            (folder / name).write_text(json.dumps(data), encoding='utf-8')
        self._run('run.diive', until='L3.1')
        self.assertNotIn('aws.csv', (folder / 'changes.txt').read_text(encoding='utf-8'))
        for name in ('record.json', 'project.json', 'report.md'):
            self.assertNotIn('jane.doe', (folder / name).read_text(encoding='utf-8'), name)

    def test_unfinished_run(self):
        """The file has no user name, the message has the full path to copy."""
        from diive.flux.postprocessingchain.stepwise import mark_unfinished, unfinished_message
        out = self.tmp / 'run.diive'
        command = f'diive fluxchain run "{self.tmp / "CH AWS.toml"}"'
        mark_unfinished(out, started='now', fluxes=['FC'], level='L2', flux='FC',
                        command=command, error=f'FC: cannot read {self.home / "a.csv"}')
        self.assertNotIn('jane.doe', (out / 'unfinished.json').read_text(encoding='utf-8'))
        message = unfinished_message(out)
        self.assertIn(command, message)
        self.assertIn(str(self.home / 'a.csv'), message)


if __name__ == '__main__':
    unittest.main()
