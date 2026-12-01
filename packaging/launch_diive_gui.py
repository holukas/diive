"""
Frozen-app entry point for the diive desktop GUI.

PyInstaller bundles this as the executable's startup script (see diive_gui.spec).
It simply calls the same launch path as the ``diive-gui`` console script.

Some tabs compute in a worker process. In the frozen app that process is the
executable itself, started again with multiprocessing's arguments;
``freeze_support()`` turns such a start into the worker and exits, before a
second GUI could open. It must run first, ahead of the diive imports.
"""
import multiprocessing
import os
import sys


def _run_loky_process():
    """Become a joblib/loky helper process and exit, if started as one.

    loky (joblib ``n_jobs``) starts the exe again in two forms that PyInstaller's
    ``freeze_support()`` does not handle: workers as ``--multiprocessing-fork <handle>``
    (it fails on the missing ``key=value``) and its resource tracker as ``-c <code>``
    (which would open a second GUI). The worker form carries no parent pid, but the
    worker needs it to take over the parent's pipe handle. The windowed exe has no
    stdout/stderr, and the worker enables ``faulthandler``, which needs a stream.
    """
    argv = sys.argv
    if len(argv) == 3 and argv[1] == "--multiprocessing-fork" and argv[2].isdigit():
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w")
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w")
        from joblib.externals.loky.backend.popen_loky_win32 import main
        main(int(argv[2]), parent_pid=os.getppid())  # exits
    if "-c" in argv[1:-1]:
        cmd = argv[argv.index("-c") + 1]
        if cmd.startswith("from joblib.externals.loky.backend.resource_tracker import main"):
            exec(cmd)
            sys.exit()


if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        _run_loky_process()
    multiprocessing.freeze_support()
    from diive.gui import launch
    sys.exit(launch())
