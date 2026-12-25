"""
IO: FILEREADER
==============

Read data files with a built-in filetype configuration (YAML) or with explicit settings.

Part of the diive library: https://github.com/holukas/diive
"""
import datetime
import fnmatch
import os
from pathlib import Path
from typing import Callable, Literal, Optional

import pandas as pd
import pandas.errors
import yaml
from pandas import DataFrame

from diive.configs.filetypes import get_filetypes
from diive.core.dfun.frames import compare_len_header_vs_data, parse_header, get_len_data, \
    sort_multiindex_columns_names, rename_cols, convert_data_to_numeric
from diive.core.times.times import continuous_timestamp_freq, TimestampSanitizer
from diive.core.utils.console import info, warn


def search_folders(searchdirs: str or list) -> list:
    """Return the paths of the given folders and of all their subfolders."""
    foundfolders = []
    if isinstance(searchdirs, str):
        searchdirs = [searchdirs]  # Use str as list
    for searchdir in searchdirs:
        for root, dirs, files in os.walk(searchdir):
            # print(root)
            foundfolders.append(root)
            # for idx, settings_file_name in enumerate(files):
            #     if fnmatch.fnmatch(settings_file_name, pattern):
            #         filepath = Path(root) / settings_file_name
            #         found_files_dict[settings_file_name] = filepath
    # foundfolders.sort()
    return foundfolders


def search_files(searchdirs: str or list, pattern: str) -> list:
    """Search folders and their subfolders for files matching a pattern.

    Args:
        searchdirs: Folder or list of folders to search.
        pattern: Filename pattern in ``fnmatch`` syntax, e.g. ``'*.csv'``.

    Returns:
        Sorted list of ``Path`` objects of the matching files.
    """
    # found_files_dict = {}
    foundfiles = []
    if isinstance(searchdirs, str):
        searchdirs = [searchdirs]  # Use str as list
    for searchdir in searchdirs:
        for root, dirs, files in os.walk(searchdir):
            for idx, settings_file_name in enumerate(files):
                if fnmatch.fnmatch(settings_file_name, pattern):
                    filepath = Path(root) / settings_file_name
                    # found_files_dict[settings_file_name] = filepath
                    foundfiles.append(filepath)
    foundfiles.sort()
    return foundfiles


class ConfigFileReader:
    """
    Load and validate configuration from YAML file and store in dict

    - kudos: https://stackoverflow.com/questions/57687058/yaml-safe-load-special-character-from-file

    """

    def __init__(self,
                 configfilepath: Path or str,
                 validation: Literal['filetype', 'meteopipe']):
        """
        Args:
            configfilepath: Path to YAML file with configuration
            validation:
                - If *filetype*, the file is checked whether it follows the
                structure of required filetype settings. These files give
                info about the structure of the respective filetype.
                - If *meteopipe*, currently no validation is done. These files
                define the QA/QC steps that are performed for each variable.
        """
        self.configfilepath = Path(configfilepath)
        self.validation = validation

    def read(self) -> dict:
        """Read the YAML config file, optionally validating it, and return it as a dict."""
        with open(self.configfilepath, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        if self.validation == 'filetype':
            validate_filetype_config(config=config)
        return config


def validate_filetype_config(config: dict):
    """Convert to required types"""

    # GENERAL
    config['GENERAL']['NAME'] = str(config['GENERAL']['NAME'])
    config['GENERAL']['DESCRIPTION'] = str(config['GENERAL']['DESCRIPTION'])
    config['GENERAL']['TAGS'] = list(config['GENERAL']['TAGS'])

    # FILE
    config['FILE']['EXTENSION'] = str(config['FILE']['EXTENSION'])
    config['FILE']['COMPRESSION'] = str(config['FILE']['COMPRESSION'])
    config['FILE']['COMPRESSION'] = None if config['FILE']['COMPRESSION'] == 'None' else config['FILE']['COMPRESSION']

    # TIMESTAMP
    config['TIMESTAMP']['DESCRIPTION'] = str(config['TIMESTAMP']['DESCRIPTION'])

    if config['TIMESTAMP']['INDEX_COLUMN'] == '-not-available-':
        config['TIMESTAMP']['INDEX_COLUMN'] = None
    else:
        config['TIMESTAMP']['INDEX_COLUMN'] = list(config['TIMESTAMP']['INDEX_COLUMN'])
        config['TIMESTAMP']['INDEX_COLUMN'] = \
            _convert_timestamp_idx_col(var=config['TIMESTAMP']['INDEX_COLUMN'])

    if config['TIMESTAMP']['DATETIME_FORMAT'] == '-not-available-':
        config['TIMESTAMP']['DATETIME_FORMAT'] = None
    else:
        config['TIMESTAMP']['DATETIME_FORMAT'] = str(config['TIMESTAMP']['DATETIME_FORMAT'])
        config['TIMESTAMP']['SHOWS_START_MIDDLE_OR_END_OF_RECORD'] = str(
            config['TIMESTAMP']['SHOWS_START_MIDDLE_OR_END_OF_RECORD'])

    # DATA
    config['DATA']['HEADER_SECTION_ROWS'] = list(config['DATA']['HEADER_SECTION_ROWS'])
    config['DATA']['SKIP_ROWS'] = list(config['DATA']['SKIP_ROWS'])
    config['DATA']['HEADER_ROWS'] = list(config['DATA']['HEADER_ROWS'])
    config['DATA']['VARNAMES_ROW'] = int(config['DATA']['VARNAMES_ROW'])
    if config['DATA']['VARUNITS_ROW'] == '-not-available-':
        config['DATA']['VARUNITS_ROW'] = None
    else:
        config['DATA']['VARUNITS_ROW'] = int(config['DATA']['VARUNITS_ROW'])
    config['DATA']['NA_VALUES'] = list(config['DATA']['NA_VALUES'])
    config['DATA']['FREQUENCY'] = str(config['DATA']['FREQUENCY'])
    config['DATA']['DELIMITER'] = str(config['DATA']['DELIMITER'])

    return config


def _convert_timestamp_idx_col(var: int or list):
    """Convert to list of tuples if needed

    Since YAML is not good at processing list of tuples,
    they are given as list of lists,
        e.g. [ [ "date", "[yyyy-mm-dd]" ], [ "time", "[HH:MM]" ] ].
    In this case, convert to list of tuples,
        e.g.  [ ( "date", "[yyyy-mm-dd]" ), ( "time", "[HH:MM]" ) ].
    """
    new = var
    if isinstance(var[0], int):
        pass
    elif isinstance(var[0], list):
        for idx, c in enumerate(var):
            new[idx] = (c[0], c[1])
    return new


class ColumnNamesSanitizer:
    """Make DataFrame column names unique by renaming duplicates.

    Some data files contain repeated column names (e.g. the same variable
    exported twice). pandas keeps such duplicates, which makes column selection
    by name ambiguous. This sanitizer detects duplicate names and appends an
    integer suffix (``COL``, ``COL.1``, ``COL.2``, ...) so every column name is
    unique, choosing the next free suffix if a suffixed name already exists.
    The first occurrence keeps its original name; a warning is emitted for each
    rename. Operates on a copy — the input DataFrame is not modified.
    """

    def __init__(self,
                 df: DataFrame):
        """
        Args:
            df: DataFrame whose column names should be made unique. Copied
                internally; the original is left unchanged.
        """
        self.df = df.copy()

        # # For testing: create a duplicate column name
        # self.df['DOY_START2'] = self.df['DOY_START'].copy()
        # self.df['DOY_START3'] = self.df['DOY_START'].copy()
        # self.df['DOY_START4'] = self.df['DOY_START'].copy()
        # rename = {'DOY_START2': 'DOY_START', 'DOY_START3': 'DOY_START', 'DOY_START4': 'DOY_START'}
        # self.df.rename(columns=rename, inplace=True)

        self._run()

    def get(self) -> DataFrame:
        """Return the DataFrame with de-duplicated column names."""
        return self.df

    def _run(self):
        self._rename_duplicate_columns()

    def _rename_duplicate_columns(self):

        # Identify the duplicate columns
        duplicate_colnames_loc = self.df.columns.duplicated()

        # List of duplicate column names
        duplicate_names = self.df.loc[:, duplicate_colnames_loc].columns.to_list()
        uniq_duplicate_names = list(set(duplicate_names))

        if uniq_duplicate_names:
            warn("Duplicate column names found — will be renamed")

            for u in uniq_duplicate_names:
                occurrences = len(self.df[u].columns)
                warn(f"There are {occurrences} columns with name {u}")

            newcols = []
            for col in self.df.columns:
                if col not in newcols:
                    pass
                else:
                    # Add integer suffix
                    counter = 0
                    newcol = col
                    while newcol in newcols:
                        # Maybe the renamed column with suffix already exists, therefore
                        # increase the integer suffix until a free name is found
                        counter += 1
                        newcol = f'{col}.{counter}'
                    warn(f"Duplicate column names found: {col} was renamed to --> {newcol}")
                    col = newcol
                newcols.append(col)

            self.df.columns = newcols


class MultiDataFileReader:
    """Read several data files of one filetype and merge them into one dataset.

    Each file is read with :class:`ReadFileType` using the configuration for the
    given ``filetype``, then merged into a single data and a single metadata
    DataFrame. Overlapping timestamps/columns are combined with
    ``DataFrame.combine_first`` (existing values take precedence; the incoming
    file fills gaps), columns are sorted, and the merged data is reindexed to a
    continuous timestamp at the filetype's frequency. Files that are empty
    (``pandas.errors.EmptyDataError``) are skipped; if that leaves no data at
    all (every file empty, or no files given), a ``ValueError`` is raised.

    Use the :attr:`data_df` and :attr:`metadata_df` properties to retrieve the
    merged results after construction.
    """

    def __init__(self, filepaths: list, filetype: str = None, output_middle_timestamp: bool = True,
                 progress_callback: Optional[Callable[[str, int, int, object], None]] = None,
                 filetypeconfig: dict = None):
        """
        Args:
            filepaths: List of file paths to read. All must be the same
                ``filetype``.
            filetype: Name of the filetype configuration to use (a key from
                :func:`diive.configs.filetypes.get_filetypes`), e.g.
                ``'DIIVE-CSV-30MIN'``.
            output_middle_timestamp: If *True*, the output timestamp index marks
                the middle of each averaging interval. Defaults to *True*.
            progress_callback: Optional callable invoked while merging so callers
                (e.g. a GUI) can report per-file progress. Called as
                ``callback(phase, done, total, filepath)`` with ``phase`` either
                ``'reading'`` (before a file is read) or ``'done'`` (after it has
                been merged); ``done`` is the count of finished files and
                ``total`` the number of files. Empty (skipped) files still emit a
                ``'done'`` event so the count stays consistent.
            filetypeconfig: Filetype settings as dict, as read from a filetype
                YAML file. Used only if *filetype* is not given.

        Raises:
            ValueError: If ``filepaths`` is empty, or if all given files are
                empty and therefore no data could be read.
        """

        # Getting configs for filetype
        if filetype:
            configfilepath = get_filetypes()[filetype]
            filetypeconfig = ConfigFileReader(configfilepath=configfilepath, validation='filetype').read()
        self.filetypeconfig = filetypeconfig
        self.filepaths = filepaths
        self.output_middle_timestamp = output_middle_timestamp
        self.progress_callback = progress_callback
        #: Texts about records that were removed or are in more than one file
        #: with other values. They are also shown as warnings.
        self.messages_ = []
        #: One dict per file with its records and gaps, see :func:`file_records`.
        self.file_records_ = []

        # Collect data from all files listed in filepaths
        self._data_df, self._metadata_df = self._get_incoming_data()

        self._data_df = continuous_timestamp_freq(data=self._data_df, freq=self.filetypeconfig['DATA']['FREQUENCY'])

    @property
    def data_df(self):
        """Get dataframe of merged files data"""
        # Both guards are unreachable from __init__ (_get_incoming_data raises
        # ValueError first) and are kept as a safety net only. Each must test its
        # own frame: metadata_df tested _data_df, so it reported on the wrong one.
        if not isinstance(self._data_df, DataFrame):
            raise ValueError('No data available.')
        return self._data_df

    @property
    def metadata_df(self):
        """Get dataframe of merged files metadata"""
        if not isinstance(self._metadata_df, DataFrame):
            raise ValueError('No metadata available.')
        return self._metadata_df

    def _get_incoming_data(self) -> tuple[DataFrame, DataFrame]:
        """Merge data across all files"""
        data_df = None
        metadata_df = None
        total = len(self.filepaths)
        for idx, filepath in enumerate(self.filepaths):
            # print(f"\n{'-' * 40}\nReading file {filepath.stem}\n{'-' * 40}")
            if self.progress_callback:
                self.progress_callback('reading', idx, total, filepath)
            try:
                reader = ReadFileType(filepath=filepath, filetypeconfig=self.filetypeconfig,
                                      output_middle_timestamp=self.output_middle_timestamp)
                incoming_data_df, incoming_metadata_df = reader.get_filedata()
                self.messages_ += reader.messages_
                self.file_records_.append(file_records(incoming_data_df, filepath))
                self._warn_no_records(self.file_records_[-1])
                if isinstance(data_df, DataFrame):
                    message = overlap_message(data_df, incoming_data_df, filepath)
                    if message:
                        warn(message)
                        self.messages_.append(message)
                data_df, metadata_df = \
                    self._merge_with_existing(incoming_data_df=incoming_data_df, data_df=data_df,
                                              incoming_metadata_df=incoming_metadata_df, metadata_df=metadata_df)
            except pandas.errors.EmptyDataError:
                self.file_records_.append(file_records(DataFrame(), filepath))
                self._warn_no_records(self.file_records_[-1])
                continue
            finally:
                if self.progress_callback:
                    self.progress_callback('done', idx + 1, total, filepath)
        if not isinstance(data_df, DataFrame):
            if not self.filepaths:
                raise ValueError("No files given: `filepaths` is empty. Check the search folder "
                                 "and the file pattern used to collect the files.")
            raise ValueError(f"No data found: all {total} given files are empty and were skipped. "
                             f"Check that the files contain data records and that the filetype "
                             f"configuration matches them (first file: {self.filepaths[0]}).")
        data_df = sort_multiindex_columns_names(df=data_df, priority_vars=None)
        return data_df, metadata_df

    def _warn_no_records(self, records: dict) -> None:
        message = no_records_message(records)
        if message:
            warn(message)
            self.messages_.append(message)

    def _merge_with_existing(self,
                             incoming_data_df: DataFrame, data_df: DataFrame,
                             incoming_metadata_df: DataFrame, metadata_df: DataFrame
                             ) -> tuple[DataFrame, DataFrame]:
        if not isinstance(data_df, DataFrame):
            data_df = incoming_data_df.copy()
            metadata_df = incoming_metadata_df.copy()
        else:
            data_df = data_df.combine_first(incoming_data_df)
            metadata_df = metadata_df.combine_first(incoming_metadata_df)
        return data_df, metadata_df


def file_records(df: DataFrame, filepath) -> dict:
    """Records and gaps of one data file.

    A record is a timestamp with at least one value. A gap is one or more
    missing records between the first and the last record.

    Args:
        df: Data of the file on a regular time grid, as the readers give them.
        filepath: Path of the file.

    Returns:
        Dict with ``path``, ``records``, ``start`` and ``end`` (None without
        records), ``gaps`` (number of gaps), ``missing`` (missing records in
        all gaps) and ``longest`` (longest gap as Timedelta, None without gaps).
    """
    out = {'path': Path(filepath), 'records': 0, 'start': None, 'end': None,
           'gaps': 0, 'missing': 0, 'longest': None}
    index = df.index[df.notna().any(axis=1)] if len(df) else df.index
    if not len(index):
        return out
    out.update(records=len(index), start=index[0], end=index[-1])
    if len(index) < len(df) and len(df) > 1:
        step = pd.Series(df.index).diff().median()
        missing = pd.Series(index).diff().iloc[1:] / step - 1
        missing = missing[missing > 0.5].round()
        if len(missing):
            out.update(gaps=len(missing), missing=int(missing.sum()),
                       longest=missing.max() * step)
    return out


def no_records_message(records: dict) -> str | None:
    """Text about a file without records, None if it has some.

    Args:
        records: Result of :func:`file_records`.
    """
    if records['records']:
        return None
    return (f"{records['path'].name}: no records. The file is empty or not complete, so the "
            f"data do not have it.")


def duplicates_message(df: DataFrame, filepath) -> str | None:
    """Text about records of one file that have the same timestamp and other
    values. The last one is used. None if there are no such records.

    Args:
        df: Data of the file with all records, before duplicates are removed.
        filepath: Path of the file.
    """
    again = df.index.notna() & df.index.duplicated(keep='last')
    if not again.any():
        return None
    old = df[again]
    kept = df[df.index.notna() & ~df.index.duplicated(keep='last')].loc[old.index]
    names, other = [], pd.Series(False, index=range(len(old)))
    for i in range(df.shape[1]):
        a, b = old.iloc[:, i].reset_index(drop=True), kept.iloc[:, i].reset_index(drop=True)
        differs = (a != b) & ~(a.isna() & b.isna())
        if differs.any():
            name = df.columns[i]
            names.append(str(name[0] if isinstance(name, tuple) else name))
            other |= differs
    if not names:
        return None
    shown = ', '.join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else '')
    return (f"{Path(filepath).name}: {int(other.sum())} record(s) have the same timestamp as "
            f"a later record in the file, with other values ({shown}). The last one is used.")


def overlap_message(existing: DataFrame, incoming: DataFrame, filepath) -> str | None:
    """Text about records of ``incoming`` that have other values than the same
    records in ``existing``. ``combine_first`` keeps the values of ``existing``.
    None if there are no such records. Only numeric columns are compared.
    """
    index = existing.index.intersection(incoming.index)
    if index.empty:
        return None
    cols = [c for c in incoming.select_dtypes('number').columns
            if c in existing.columns and pd.api.types.is_numeric_dtype(existing[c])]
    a, b = existing.loc[index, cols], incoming.loc[index, cols]
    other = (a != b) & a.notna() & b.notna()
    n = int(other.any(axis=1).sum())
    if not n:
        return None
    names = [str(c) for c in other.columns[other.any()]]
    shown = ', '.join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else '')
    return (f"{Path(filepath).name}: {n} of its records are also in an earlier file, with "
            f"other values ({shown}). The values of the earlier file are used.")


class ReadFileType:
    """Read a single data file using the settings of a filetype configuration."""

    def __init__(self,
                 filepath: str or Path,
                 filetypeconfig: dict = None,
                 filetype: str = None,
                 data_nrows: int = None,
                 output_middle_timestamp: bool = True):
        """Read the file. Get the result with :meth:`get_filedata`.

        Args:
            filepath: Path to the data file.
            filetypeconfig: Filetype settings as dict, as read from a filetype
                YAML file. Used only if *filetype* is not given.
            filetype: Name of a built-in filetype configuration (a key from
                :func:`diive.configs.filetypes.get_filetypes`), e.g.
                ``'EDDYPRO-FLUXNET-CSV-30MIN'``. Takes precedence over
                *filetypeconfig*.
            data_nrows: Number of data rows to read. None reads all rows.
            output_middle_timestamp: If True, the output timestamp index marks
                the middle of each averaging interval.

        Example:
            See ``examples/io/io_read_single_file_with_readfiletype.py``.
        """
        self.filepath = Path(filepath)
        self.data_nrows = data_nrows
        self.output_middle_timestamp = output_middle_timestamp
        #: Texts about records that were removed, also shown as warnings.
        self.messages_ = []

        if filetype:
            # Read settins for specified filetype
            _available_filetypes = get_filetypes()
            self.filetypeconfig = ConfigFileReader(_available_filetypes[filetype], validation='filetype').read()
        else:
            # Use provided settings dict
            self.filetypeconfig = filetypeconfig

        self.data_df, self.metadata_df = self._readfile()

    def get_filedata(self) -> tuple[DataFrame, DataFrame]:
        """Return the ``(data_df, metadata_df)`` read from the file."""
        return self.data_df, self.metadata_df

    def _readfile(self) -> tuple[DataFrame, DataFrame]:
        """Load data"""
        info(f"Reading file {self.filepath.name} ...")
        datafilereader = DataFileReader(
            filepath=self.filepath,
            data_skip_rows=self.filetypeconfig['DATA']['SKIP_ROWS'],
            data_header_rows=self.filetypeconfig['DATA']['HEADER_ROWS'],
            data_header_section_rows=self.filetypeconfig['DATA']['HEADER_SECTION_ROWS'],
            data_varnames_row=self.filetypeconfig['DATA']['VARNAMES_ROW'],
            data_varunits_row=self.filetypeconfig['DATA']['VARUNITS_ROW'],
            data_na_vals=self.filetypeconfig['DATA']['NA_VALUES'],
            data_delimiter=self.filetypeconfig['DATA']['DELIMITER'],
            data_freq=self.filetypeconfig['DATA']['FREQUENCY'],
            data_nrows=self.data_nrows,
            timestamp_idx_col=self.filetypeconfig['TIMESTAMP']['INDEX_COLUMN'],
            timestamp_datetime_format=self.filetypeconfig['TIMESTAMP']['DATETIME_FORMAT'],
            timestamp_start_middle_end=self.filetypeconfig['TIMESTAMP']['SHOWS_START_MIDDLE_OR_END_OF_RECORD'],
            output_middle_timestamp=self.output_middle_timestamp,
            compression=self.filetypeconfig['FILE']['COMPRESSION']
        )
        data_df, metadata_df = datafilereader.get_data()
        self.messages_ = datafilereader.messages_
        return data_df, metadata_df


def _text_values_message(raw: DataFrame, numeric: DataFrame) -> str | None:
    """What :func:`convert_data_to_numeric` removed from columns with numbers:
    text such as ``5,3`` or ``#DIV/0!``. Columns with only text (``filename``) are not
    data and are not named, unless the text is numbers with a decimal comma."""
    n, names, example = 0, [], None
    for i in range(raw.shape[1]):
        column = raw.iloc[:, i]
        if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_datetime64_any_dtype(column):
            continue
        values = numeric.iloc[:, i]
        lost = column[(column.notna() & values.isna()).to_numpy()].astype(str).str.strip()
        lost = lost[lost != '']
        if lost.empty or not (values.notna().any()
                              or lost.str.fullmatch(r'[+-]?\d*,\d+').any()):
            continue
        n += len(lost)
        name = raw.columns[i]
        names.append(str(name[0] if isinstance(name, tuple) else name))
        example = example or lost.iloc[0]
    if not names:
        return None
    shown = ', '.join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else '')
    return (f"{n} value(s) in column(s) {shown} are text and not numbers, for example "
            f"{example!r}. They are missing in the data.")


class DataFileReader:
    """Read a single data file with explicitly provided settings.

    Use this for files without a built-in filetype configuration. With a
    configuration, :class:`ReadFileType` passes its settings here.
    Get the result with :meth:`get_data`.

    Example:
        See ``examples/io/io_read_single_file_with_datafilereader.py``.
    """

    def __init__(
            self,
            filepath: Path or str,
            data_header_section_rows: list = None,
            data_skip_rows: list = None,
            data_header_rows: list = None,
            data_varnames_row: int = None,
            data_varunits_row: int = None,
            data_na_vals: list = None,
            data_delimiter: str = None,
            data_freq: str = None,
            data_nrows: int = None,
            timestamp_idx_col: list = None,
            timestamp_datetime_format: str = None,
            timestamp_start_middle_end: str = 'END',
            output_middle_timestamp: bool = True,
            compression: str = None
    ):
        """Read the file.

        Args:
            filepath: Path to the data file.
            data_header_section_rows: Rows at the start of the file that come
                before the data (the whole header section), skipped when the
                data are parsed.
            data_skip_rows: Rows ignored when the header is parsed, e.g.
                ``[0, 1, 2]`` ignores the first three rows of the file.
            data_header_rows: Header rows with variable names and units.
            data_varnames_row: Row index of the variable names, counted after
                *data_skip_rows* are removed.
            data_varunits_row: Row index of the variable units, counted after
                *data_skip_rows* are removed. None if the file has no units row.
            data_na_vals: Values read as missing, e.g. ``[-9999]``.
            data_delimiter: Column delimiter, e.g. ``','``.
            data_freq: Expected time resolution, e.g. ``'30min'``. The detected
                frequency must match it.
            data_nrows: Number of data rows to read. None reads all rows.
            timestamp_idx_col: Columns (names or positions) that make up the
                timestamp. Several columns are joined with a space before
                parsing. None means the data get no timestamp index.
            timestamp_datetime_format: Format of the joined timestamp string,
                e.g. ``'%Y%m%d%H%M'``.
            timestamp_start_middle_end: Whether the timestamp in the file marks
                the ``'start'``, ``'middle'`` or ``'end'`` of the averaging
                interval. The index is named ``TIMESTAMP_<START|MIDDLE|END>``.
            output_middle_timestamp: If True, the output timestamp index marks
                the middle of each averaging interval.
            compression: Compression of the file as understood by
                ``pandas.read_csv``, e.g. ``'gzip'``. None for uncompressed files.
        """

        self.filepath = filepath if isinstance(filepath, Path) else Path(filepath)

        self.data_header_section_rows = data_header_section_rows
        self.data_skip_rows = data_skip_rows
        self.data_header_rows = data_header_rows
        self.data_varnames_row = data_varnames_row
        self.data_varunits_row = data_varunits_row
        self.data_na_vals = data_na_vals
        self.data_freq = data_freq
        self.data_delimiter = data_delimiter
        self.data_nrows = data_nrows

        self.timestamp_datetime_format = timestamp_datetime_format
        self.timestamp_start_middle_end = timestamp_start_middle_end
        self.timestamp_idx_col = timestamp_idx_col
        self.output_middle_timestamp = output_middle_timestamp
        self.compression = compression

        self.data_df = pd.DataFrame()
        self.metadata_df = pd.DataFrame()
        self.generated_missing_header_cols_list = []
        #: Texts about records that were removed, also shown as warnings.
        self.messages_ = []

        self._read()

    def _read(self):

        # Parse variable names and units, get number of columns for header
        varnames_list, varunits_list, n_cols_header = parse_header(
            filepath=self.filepath,
            skiprows=self.data_skip_rows,
            headerrows=self.data_header_rows,
            varnames_row=self.data_varnames_row,
            varunits_row=self.data_varunits_row,
            delimiter=self.data_delimiter or ',',
            compression=self.compression or 'infer')

        # Get number of columns for data
        n_cols_data = get_len_data(
            filepath=self.filepath,
            skiprows=self.data_skip_rows,
            headerrows=self.data_header_rows,
            delimiter=self.data_delimiter or ',',
            compression=self.compression or 'infer')

        # Check for missing header columns (in case there are more data cols than header cols)
        varnames_list, varunits_list, self.generated_missing_header_cols_list = compare_len_header_vs_data(
            n_cols_data=n_cols_data,
            n_cols_header=n_cols_header,
            varnames_list=varnames_list,
            varunits_list=varunits_list
        )

        # Parse file
        self.data_df = self._parse_file(varnames_list=varnames_list)

        # Sanitize timestamp
        if self.timestamp_idx_col:
            message = duplicates_message(self.data_df, self.filepath)
            if message:
                warn(message)
                self.messages_.append(message)
            sanitizer = TimestampSanitizer(data=self.data_df,
                                           output_middle_timestamp=self.output_middle_timestamp,
                                           nominal_freq=self.data_freq)
            self.data_df = sanitizer.get()
            n_removed = sanitizer.get_status()['rows_removed_nat']
            if n_removed:
                message = (f"{self.filepath.name}: {n_removed} record(s) removed, because "
                           f"their timestamp cannot be read.")
                warn(message)
                self.messages_.append(message)

        # Make data numeric
        raw = self.data_df
        self.data_df = convert_data_to_numeric(df=raw)
        message = _text_values_message(raw, self.data_df)
        if message:
            message = f"{self.filepath.name}: {message}"
            warn(message)
            self.messages_.append(message)

        # Get metadata, info about variables, units and more
        self.metadata_df = self._get_metadata(varnames_list=varnames_list, varunits_list=varunits_list)

        # self.data_df = flatten_multiindex_all_df_cols(df=self.data_df, keep_first_row_only=True)

        self.data_df = ColumnNamesSanitizer(df=self.data_df).get()

    def _get_metadata(self, varnames_list, varunits_list) -> DataFrame:
        """Create separate dataframe collecting metadata for each variable
        Metadata contains units, tags and time added.
        """
        # _flatcols = [col[0] for col in self.data_df.columns]
        index = ['UNITS', 'TAGS', 'ADDED']
        data_metadata_df = pd.DataFrame(columns=varnames_list, index=index)
        addtime = datetime.datetime.now()  # Datetime of when var was added
        # Look units up by name: data_df no longer has the timestamp columns, so
        # its positions are shifted against the header lists (L323).
        units = {}
        for name, unit in zip(varnames_list, varunits_list):
            units.setdefault(name, unit)
        for varix, varname in enumerate(self.data_df.columns):
            data_metadata_df.loc['UNITS', varname] = units.get(varname)
            data_metadata_df.loc['TAGS', varname] = ["#orig"]
            data_metadata_df.loc['ADDED', varname] = addtime
            data_metadata_df.loc['VARINDEX', varname] = varix
        data_metadata_df = data_metadata_df.transpose()
        return data_metadata_df

    def get_data(self) -> tuple[DataFrame, DataFrame]:
        """Return the ``(data_df, metadata_df)`` read from the file."""
        return self.data_df, self.metadata_df

    def _convert_timestamp_idx_col(self, var):
        """Convert to list of tuples if needed

        Since YAML is not good at processing list of tuples,
        they are given as list of lists,
            e.g. [ [ "date", "[yyyy-mm-dd]" ], [ "time", "[HH:MM]" ] ].
        In this case, convert to list of tuples,
            e.g.  [ ( "date", "[yyyy-mm-dd]" ), ( "time", "[HH:MM]" ) ].
        """
        new = var
        if isinstance(var[0], int):
            pass
        elif isinstance(var[0], list):
            for idx, c in enumerate(var):
                new[idx] = (c[0], c[1])
        return new

    def _configure_timestamp_parsing(self):
        """Configure column settings for parsing dates / times correctly."""

        # Check filetype settings info about timestamp
        # Column name for timestamp index
        parsed_index_col = f"TIMESTAMP_{self.timestamp_start_middle_end.upper()}"

        # Create temporary column name for parsed index :: v0.41.0
        # This solves the issue that a column named *parsed_index_col* might already be
        # present in the dataset. In that case, parsing would not work and the code would
        # raise an exception (e.g., "ValueError: Date column TIMESTAMP_END already in dict").
        # The temporary column name will be changed to the correct name after data were
        # read (see below).
        _temp_parsed_index_col = f"_temp_{parsed_index_col}"

        parse_dates = self.timestamp_idx_col  # Columns used for creating the timestamp index
        parse_dates = {_temp_parsed_index_col: parse_dates}
        # date_parser = lambda x: dt.datetime.strptime(x, self.timestamp_datetime_format)
        # date_parser = lambda x: pd.to_datetime(x, format=self.timestamp_datetime_format, errors='coerce')
        return parse_dates, parsed_index_col, _temp_parsed_index_col

    def _parse_file(self, varnames_list):
        """Parse data file without parsing the header, columns names are given in *names* kwarg."""

        # if self.timestamp_idx_col:
        #     parse_dates, parsed_index_col, _temp_parsed_index_col = self._configure_timestamp_parsing()

        # TODO hier
        df = pd.read_csv(
            filepath_or_buffer=self.filepath,
            skiprows=self.data_header_section_rows,
            header=None,
            na_values=self.data_na_vals,  # warning
            encoding='utf-8',
            delimiter=self.data_delimiter,
            index_col=None,
            engine='python',  # todo 'python', 'c'
            nrows=self.data_nrows,
            compression=self.compression,
            on_bad_lines='warn',
            names=varnames_list,
            skip_blank_lines=True,
            dtype=None
            # date_format=self.timestamp_datetime_format,
            # parse_dates=self.timestamp_idx_col,
            # parse_dates=parse_dates,
            # keep_date_col=False,
            # usecols=None,
            # mangle_dupe_cols=True,  # deprecated since pandas 2.0
            # date_parser=date_parser,  # deprecated since pandas 2.0
        )

        if self.timestamp_idx_col:
            df = self._parse_timestamp_index(df=df)

        return df

    def _parse_timestamp_index(self, df: DataFrame) -> DataFrame:
        # Column name for timestamp index
        parsed_index_col = f"TIMESTAMP_{self.timestamp_start_middle_end.upper()}"

        # Create temporary column name for parsed index
        # This solves the issue that a column named *parsed_index_col* might already be
        # present in the dataset. In that case, parsing would not work and the code would
        # raise an exception (e.g., "ValueError: Date column TIMESTAMP_END already in dict").
        # The temporary column name will be changed to the correct name after data were
        # read (see below).
        _temp_parsed_index_col = f"_temp_{parsed_index_col}"

        # Columns can be given by name or by position. Turn positions into names
        # first: each column is dropped once it is used, which shifts the
        # positions of the columns after it (L343).
        tscols = []
        for col in self.timestamp_idx_col:
            if isinstance(col, str):
                tscols.append(col)
            elif isinstance(col, int):
                tscols.append(df.columns[col])
            else:
                raise TypeError(f"Error: unable to parse timestamp column with setting INDEX_COLUMN: {col}.")

        # Construct timestamp as string
        text = ''
        for i, col in enumerate(tscols):
            part = df[col]
            if pd.api.types.is_float_dtype(part) and (part.dropna() % 1 == 0).all():
                # One empty timestamp turns a column of numbers into floats: 202407030030.0
                part = part.astype('Int64')
            text = text + part.astype(str)
            df = df.drop(col, axis=1, inplace=False)  # Remove col from df
            if i < len(tscols) - 1:
                text += ' '

        # Convert parsed timestamp string to datetime. A copy joins the blocks of
        # a file with many columns, else pandas gives a PerformanceWarning.
        df = df.copy()
        df[_temp_parsed_index_col] = pd.to_datetime(text, format=self.timestamp_datetime_format,
                                                    errors='coerce')

        # Check if column with the same name as *parsed_index_col* exists and drop
        if parsed_index_col in df.columns:
            df = df.drop(parsed_index_col, axis=1)

        # Rename temporary column name for parsed index to correct name
        df = rename_cols(df=df, renaming_dict={_temp_parsed_index_col: parsed_index_col})
        df = df.set_index(parsed_index_col, inplace=False)
        return df
