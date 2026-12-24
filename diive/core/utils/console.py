"""
CONSOLE
=======

Shared Rich console and structured output helpers for the diive library.

Single module-level Console instance shared across all modules.  Import the
helpers directly::

    from diive.core.utils.console import rule, info, success, warn, detail

Verbosity constants (pass as ``verbose=`` to any helper):

    VERBOSE_SILENT   = 0  — no output
    VERBOSE_ERROR    = 1  — errors and warnings only
    VERBOSE_PROGRESS = 2  — section headers and key results  (default)
    VERBOSE_DEBUG    = 3  — all detail lines

Part of the diive library: https://github.com/holukas/diive
"""

import contextlib
import io
import threading
import time
import warnings
from pathlib import Path

from rich.console import Console
from rich.text import Text

from diive.core.utils.paths import hide_home

try:  # reuse Rich's own check so diive renders the way Rich decides to
    from rich.console import _is_jupyter
except ImportError:  # pragma: no cover - private API renamed/removed
    def _is_jupyter() -> bool:
        return False

VERBOSE_SILENT = 0
VERBOSE_ERROR = 1
VERBOSE_PROGRESS = 2
VERBOSE_DEBUG = 3


class _TeeConsole(Console):
    """Rich Console that also forwards output to registered mirror consoles.

    Lets an external consumer (e.g. the desktop GUI) receive a copy of all
    library console output without the library depending on it: register a
    mirror with :func:`add_console_sink` and it gets every ``print`` / ``log``
    / ``rule`` call. Mirror errors are swallowed so a failing sink never breaks
    library output.
    """

    def __init__(self, *args, **kwargs) -> None:
        """Create the tee console with an empty list of mirror sinks."""
        super().__init__(*args, **kwargs)
        self._mirrors: list = []

    def add_mirror(self, mirror) -> None:
        """Register a mirror sink to receive copies of console output."""
        if mirror not in self._mirrors:
            self._mirrors.append(mirror)

    def remove_mirror(self, mirror) -> None:
        """Unregister a previously added mirror sink (no-op if absent)."""
        if mirror in self._mirrors:
            self._mirrors.remove(mirror)

    def _forward(self, method: str, args, kwargs) -> None:
        for mirror in list(self._mirrors):
            try:
                getattr(mirror, method)(*args, **kwargs)
            except Exception:
                pass  # a broken sink must not break library output

    def print(self, *args, **kwargs) -> None:
        """Print and forward the call to every registered mirror. During a
        :func:`quiet_console` block the text goes to the log of the block."""
        if _quiet is None:
            super().print(*args, **kwargs)
        else:
            _quiet.print(super().print, args, kwargs)
        self._forward("print", args, kwargs)

    def log(self, *args, **kwargs) -> None:
        """Log and forward the call to every registered mirror."""
        # `log` writes directly (it does not route through `self.print`), so it
        # must forward to mirrors itself.
        if _quiet is None:
            super().log(*args, **kwargs)
        else:
            _quiet.print(super().log, args, kwargs, method="log")
        self._forward("log", args, kwargs)

    # NOTE: no `rule` override. Rich's `Console.rule()` renders via `self.print`,
    # which is already overridden to forward — overriding `rule` too would
    # forward each rule to mirrors twice (once as the Rule renderable via print,
    # once again here).


#: Folder of the diive package, to tell its Python warnings from those of other packages.
_PACKAGE = Path(__file__).resolve().parents[2]


class QuietLog:
    """Where the console text goes during a :func:`quiet_console` block.

    All text goes to a log. The console shows only warnings, errors, the text
    from :func:`show` and the status line. Use :func:`quiet_console` to make one.
    """

    #: Characters per line of the log.
    WIDTH = 160
    #: Least number of seconds between two status lines where a line cannot be
    #: written over (a file, a pipe, a notebook).
    EVERY = 30.0

    def __init__(self, verbose: bool = False, hold: bool = False):
        self.verbose = verbose
        self.hold = hold
        self.held = []  # the warnings that were not shown because of hold
        self.showing = False
        self._file = io.StringIO()
        self._log = self._console(self._file)
        self._lock = threading.RLock()
        self._status = None  # (text, start time)
        self._detail = ''
        self._width = 0  # characters of the status line on the screen
        self._last = 0.0
        self._stop = None

    def _console(self, file) -> Console:
        return Console(file=file, width=self.WIDTH, highlight=False, color_system=None,
                       force_terminal=False, force_jupyter=False, legacy_windows=False)

    def open(self, path) -> None:
        """Write the log to ``path`` from now on, with the text so far. A file
        that cannot be written gives a warning, and the log stays in memory."""
        try:
            file = open(path, 'w', encoding='utf-8')
        except OSError as err:
            warn(f"The log cannot be written ({err}).")
            return
        with self._lock:
            file.write(self._file.getvalue())
            file.flush()
            self._file = file
            self._log = self._console(file)

    def text(self) -> str:
        """The log, as long as it is not in a file."""
        return self._file.getvalue() if isinstance(self._file, io.StringIO) else ''

    def print(self, output, args, kwargs, method: str = 'print') -> None:
        """Write to the log, and with ``output`` to the console if the text is shown."""
        with self._lock:
            try:
                # The user shares the log with the result folder
                getattr(self._log, method)(
                    *(hide_home(a) if isinstance(a, str) else a for a in args), **kwargs)
                self._file.flush()
            except (OSError, ValueError):
                pass  # a full disk must not stop the run
            if self.showing or self.verbose:
                self._clear()
                output(*args, **kwargs)
                self._draw()

    @contextlib.contextmanager
    def shown(self):
        """The text of the block goes to the console too."""
        before, self.showing = self.showing, True
        try:
            yield
        finally:
            self.showing = before

    # --- status line
    def start(self, text: str) -> None:
        """Show ``text`` with the time so far until :meth:`stop`. A terminal
        writes the line again each second. Elsewhere there is one line about
        every ``EVERY`` seconds, and none for a short step."""
        self.stop()
        if self.verbose:
            return
        self._status, self._detail = (text, time.monotonic()), ''
        self._last = time.monotonic()
        self._stop = threading.Event()
        threading.Thread(target=self._tick, args=(self._stop,), daemon=True).start()
        with self._lock:
            self._draw()

    def detail(self, text: str) -> None:
        """What the current step does now, for the status line."""
        with self._lock:
            self._detail = text
            self._draw()

    def stop(self) -> None:
        """Remove the status line."""
        if self._stop is not None:
            self._stop.set()
        with self._lock:
            self._clear()
            self._status = self._stop = None

    def _tick(self, stop) -> None:
        while not stop.wait(1.0):
            with self._lock:
                if self._stop is stop:
                    self._draw()

    def _draw(self) -> None:
        if self._status is None:
            return
        text, t0 = self._status
        now = time.monotonic()
        line = f"{text}  {self._detail + ', ' if self._detail else ''}{_elapsed(now - t0)} ..."
        try:
            if console.is_terminal and not console.is_dumb_terminal:
                line = line[:max(console.width - 1, 1)]
                console.file.write('\r' + line.ljust(self._width))
                console.file.flush()
                self._width = len(line)
            elif now - self._last >= self.EVERY:
                self._last = now
                console.file.write(line + '\n')
                console.file.flush()
        except (OSError, ValueError):
            pass  # the console is closed

    def _clear(self) -> None:
        if self._width:
            try:
                console.file.write('\r' + ' ' * self._width + '\r')
                console.file.flush()
            except (OSError, ValueError):
                pass
            self._width = 0

    def warning(self, message, category, filename, lineno, file=None, line=None) -> None:
        """``warnings.showwarning`` of the block. The user sees the warnings of
        diive. The warnings of other packages go to the log only."""
        text = f"{category.__name__}: {message} ({filename}:{lineno})"
        with self._lock:
            self._log.print(hide_home(text), markup=False)
        ours = _PACKAGE in Path(filename).resolve().parents
        if ours and issubclass(category, (UserWarning, FutureWarning)) and not self.verbose:
            from rich.markup import escape
            warn(escape(str(message)))
        elif self.verbose:
            with self.shown():
                console.print(text, markup=False)

    def close(self) -> None:
        """Stop the status line and close the log file."""
        self.stop()
        if not isinstance(self._file, io.StringIO):
            self._file.close()


#: The active :func:`quiet_console` block.
_quiet: QuietLog | None = None


@contextlib.contextmanager
def quiet_console(verbose: bool = False, hold: bool = False):
    """Keep the console short: all text goes to a log, and the console shows
    only warnings, errors and the text from :func:`show`.

    Mirrors (:func:`add_console_sink`) still get all text. A block in another
    block uses the log of the outer one.

    Args:
        verbose: Show all text on the console too.
        hold: Collect the warnings in ``held`` of the log and do not show them,
            for a caller that shows them itself.

    Yields:
        The :class:`QuietLog`. Its ``open(path)`` writes the log to a file.
    """
    global _quiet
    if _quiet is not None:
        yield _quiet
        return
    log = QuietLog(verbose=verbose, hold=hold)
    _quiet = log
    try:
        with warnings.catch_warnings():
            warnings.showwarning = log.warning
            yield log
    finally:
        log.stop()
        _quiet = None
        log.close()


def show(text: str) -> None:
    """Print plain text that a :func:`quiet_console` block shows. Outside a
    block the same as ``console.print``. The text is not wrapped, so a path or
    a command in it can be copied."""
    with _quiet.shown() if _quiet is not None else contextlib.nullcontext():
        console.print(text, markup=False, highlight=False, soft_wrap=True)


def status(text: str) -> None:
    """Say what a long step does now, for example ``'XGBoost, scenario 2 of 3'``.
    Shown in the status line of a :func:`quiet_console` block, else nothing."""
    if _quiet is not None:
        _quiet.detail(text)


#: Width the shared console renders at inside Jupyter. Terminals auto-detect
#: their width; Jupyter otherwise falls back to a fixed 80 columns, which wraps
#: the wider report tables.
_JUPYTER_CONSOLE_WIDTH = 100


def _build_console() -> _TeeConsole:
    """Build the shared console configured for the current environment.

    Rich freezes ``is_jupyter`` at construction, so this is decided once for the
    session (in a notebook, diive is imported in-kernel, so detection is
    correct). In Jupyter, pin the Jupyter renderer and a wider width so the
    report tables do not wrap at 80 columns; in a terminal, let Rich
    auto-detect.
    """
    if _is_jupyter():
        return _TeeConsole(highlight=False, force_jupyter=True,
                           width=_JUPYTER_CONSOLE_WIDTH)
    return _TeeConsole(highlight=False)


console = _build_console()

#: Rule line style. Rich's default rule renders bright green (#00ff00), which is
#: illegible on a white notebook background; use a neutral grey in Jupyter and
#: keep the terminal default (None) elsewhere.
_rule_line_style: str | None = "grey50" if _is_jupyter() else None


def refresh_console() -> None:
    """Rebuild the shared console for the current environment, keeping mirrors.

    ``is_jupyter`` is fixed when a Rich ``Console`` is built, so a diive import
    that ran before the interactive frontend was ready would keep terminal
    settings. Call this to re-detect. The structured helpers below always use
    the current console; modules that imported ``console`` by name keep the
    previous object.
    """
    global console, _rule_line_style
    mirrors = list(getattr(console, "_mirrors", []))
    console = _build_console()
    _rule_line_style = "grey50" if _is_jupyter() else None
    for mirror in mirrors:
        console.add_mirror(mirror)


def add_console_sink(mirror) -> None:
    """Register a mirror console to receive a copy of all library output.

    Args:
        mirror: Any object with ``print`` / ``log`` / ``rule`` methods (e.g. a
            Rich ``Console`` writing to a GUI panel).
    """
    console.add_mirror(mirror)


def remove_console_sink(mirror) -> None:
    """Stop forwarding library output to a previously registered mirror."""
    console.remove_mirror(mirror)


# Verbosity used by a helper call that does not pass `verbose=` itself. Most of
# the library threads a `verbose` argument through, but plenty of functions have
# no verbosity parameter at all and still want to emit a debug line; without a
# module default those lines could never print, whatever the caller did, because
# the old per-helper default (VERBOSE_PROGRESS) sat *below* `detail`'s own
# min_level (VERBOSE_DEBUG). Set it with `set_verbosity()`.
_default_verbose: int = VERBOSE_PROGRESS


def set_verbosity(level: int | bool) -> None:
    """Set the verbosity used by helper calls that do not pass ``verbose=``.

    Args:
        level: One of ``VERBOSE_SILENT`` (0), ``VERBOSE_ERROR`` (1),
            ``VERBOSE_PROGRESS`` (2, the default) or ``VERBOSE_DEBUG`` (3).
            ``VERBOSE_DEBUG`` is what makes ``detail()`` lines appear.
            A bool also works: True means ``VERBOSE_PROGRESS``, False means
            ``VERBOSE_SILENT``.
    """
    global _default_verbose
    _default_verbose = _vlevel(level)


def get_verbosity() -> int:
    """Return the verbosity applied to helper calls that do not pass ``verbose=``."""
    return _default_verbose


def _vlevel(verbose: int | bool | None) -> int:
    """Normalize bool, int or None (= the module default) to an int verbosity level."""
    if verbose is None:
        return _default_verbose
    if isinstance(verbose, bool):
        return VERBOSE_PROGRESS if verbose else VERBOSE_SILENT
    return int(verbose)


def rule(title: str = '', *, verbose: int | bool | None = None,
         min_level: int = VERBOSE_PROGRESS) -> None:
    """Print a horizontal rule with an optional centred title."""
    if _vlevel(verbose) >= min_level:
        styled = f"[bold blue]{title}[/bold blue]" if title else ""
        if _rule_line_style is not None:
            console.rule(styled, style=_rule_line_style)
        else:
            console.rule(styled)


def info(msg: str, *, verbose: int | bool | None = None,
         min_level: int = VERBOSE_PROGRESS) -> None:
    """Print an informational line (cyan bullet)."""
    if _vlevel(verbose) >= min_level:
        console.print(f"  [cyan]>[/cyan] {msg}")


def success(msg: str, *, verbose: int | bool | None = None,
            min_level: int = VERBOSE_PROGRESS) -> None:
    """Print a success line (green check)."""
    if _vlevel(verbose) >= min_level:
        console.print(f"  [green]v[/green] {msg}")


def _print_shown(text: str, hold: str | None = None) -> None:
    """Print a warning or an error, also in a :func:`quiet_console` block."""
    if _quiet is None:
        console.print(text)
    elif hold is not None and _quiet.hold and not _quiet.verbose:
        _quiet.held.append(Text.from_markup(hold).plain)
        console.print(text)  # to the log only
    else:
        with _quiet.shown():
            console.print(text, soft_wrap=True)


def warn(msg: str, *, verbose: int | bool | None = None,
         min_level: int = VERBOSE_ERROR) -> None:
    """Print a warning line (yellow exclamation)."""
    if _vlevel(verbose) >= min_level:
        _print_shown(f"  [yellow]![/yellow] {msg}", hold=msg)


def error(msg: str, *, verbose: int | bool | None = None,
          min_level: int = VERBOSE_ERROR) -> None:
    """Print an error line (bold red cross)."""
    if _vlevel(verbose) >= min_level:
        _print_shown(f"  [bold red]x[/bold red] {msg}")


def detail(msg: str, *, verbose: int | bool | None = None,
           min_level: int = VERBOSE_DEBUG) -> None:
    """Print a dim detail line (only at VERBOSE_DEBUG level by default)."""
    if _vlevel(verbose) >= min_level:
        console.print(f"  [dim]{msg}[/dim]")


def vspace(text: str = "", *, verbose: int | bool | None = None,
           min_level: int = VERBOSE_PROGRESS) -> None:
    """Print a blank separator line in a terminal / GUI log, nothing in Jupyter.

    A blank line cleanly separates report phases in a terminal, but in Jupyter
    every ``console.print`` is a separate display block with its own margin, so
    an empty print becomes a full empty block of dead vertical space. Suppress
    it there to keep notebook output dense. ``text`` lets a caller reproduce a
    wider terminal gap (e.g. ``"\\n"``); it is still dropped in Jupyter.
    """
    if _vlevel(verbose) >= min_level and not _is_jupyter():
        console.print(text)


def _elapsed(seconds: float) -> str:
    """Format a duration as ``'45 s'``, ``'3 min 05 s'`` or ``'1 h 02 min'``."""
    s = int(round(seconds))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s // 3600} h {(s % 3600) // 60:02d} min"


class Progress:
    """Rate-limited progress lines for a long loop: which step, how far, how long so far.

    Prints the first step, then a step only when ``every`` seconds have passed since the
    last line, and a closing line from :meth:`done`. The lines appear from
    ``VERBOSE_ERROR`` (1) on, so a run that keeps the console quiet still shows that it
    is working and where; ``VERBOSE_SILENT`` (0) switches them off.

    Example:
        >>> years = [2021, 2022, 2023]
        >>> p = Progress("Feature reduction", total=len(years))
        >>> for year in years:
        ...     p.step(str(year))  # then the work of this year
        >>> p.done()
    """

    def __init__(self, label: str, total: int, *, verbose: int | bool | None = None,
                 every: float = 30.0, min_level: int = VERBOSE_ERROR):
        """
        Args:
            label: What the loop does, the start of every line.
            total: Number of steps.
            verbose: Verbosity of the caller.
            every: Least number of seconds between two step lines.
            min_level: Least verbosity at which the lines appear.
        """
        self._clock = time.monotonic
        self.label = label
        self.total = total
        self.every = every
        self._show = _vlevel(verbose) >= min_level
        self._i = 0
        self._t0 = self._clock()
        self._last = None

    def step(self, what: str = '') -> None:
        """Count the step that starts now; print it if ``every`` seconds have passed."""
        self._i += 1
        now = self._clock()
        if self._show and (self._last is None or now - self._last >= self.every):
            what = f" ({what})" if what else ''
            console.print(f"  [cyan]>[/cyan] {self.label}: step {self._i} of {self.total}{what}, "
                          f"{_elapsed(now - self._t0)} so far")
            self._last = now

    def done(self, what: str = '') -> None:
        """Print the closing line with the total time."""
        if self._show:
            what = f", {what}" if what else ''
            console.print(f"  [green]v[/green] {self.label}: {self._i} of {self.total} done in "
                          f"{_elapsed(self._clock() - self._t0)}{what}")
