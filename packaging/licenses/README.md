# License texts for the Windows app

`diive_gui.spec` copies the license files of every Python distribution in the
build into `licenses/<distribution>/` in the app folder. Some wheels contain no
usable license file. The spec then takes the texts in this folder:

- `Apache-2.0.txt`: for xgboost (Apache-2.0, its wheel has no license file).
- `LGPL-3.0.txt` and `Qt-PySide6-NOTICE.txt`: for PySide6, PySide6-Essentials,
  PySide6-Addons and Shiboken6. Their wheels contain only the Qt commercial
  license reference, but the app uses them under LGPL-3.0.

The build prints every distribution that still has no license text. Add a text
here and an entry in `_LICENSE_FALLBACK` in the spec for each one.
