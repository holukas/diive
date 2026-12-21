.. _installation:

============
Installation
============

diive needs **Python 3.12 or 3.13**. The steps below install Python for you, so you do not need
to install it separately.

Install diive into its own **environment**: a folder with one Python installation and the packages
you add to it. Then diive and the other Python projects on your computer do not change the
packages of each other.

On Windows, the desktop app also runs without Python and without an environment. See the next
section.

Windows app without Python
==========================

Each `release <https://github.com/holukas/diive/releases/latest>`_ includes the desktop app for
Windows as a zip file. It contains all that the app needs. You do not install anything else.

1. **Download** the file ``diive-gui-...-win64.zip`` under **Assets** on the release page.
2. **Unzip** it to a folder of your choice, for example in your Documents folder.
3. **Start** ``diive-gui.exe`` in the unzipped folder.

The app is not signed, so Windows can show a SmartScreen warning the first time. Click
**More info**, then **Run anyway**.

**Updating to a new release.** Download and unzip the zip file of the new release, and delete the
old folder. The app keeps its settings in your user profile, so the new release uses them too.
Save your projects outside the app folder. If you do not, you delete them with the old folder.

The app contains the same functions as ``diive[gui]``. To use diive in your own Python code,
install the library as described below.

Library and desktop app with conda
==================================

This is the recommended way for new Python users. `conda <https://conda-forge.org/download/>`_
manages the environment, and `pip <https://pip.pypa.io/>`_ installs diive from
`PyPI <https://pypi.org/project/diive/>`_.

1. **Install conda.** Download and install `Miniforge <https://conda-forge.org/download/>`_, a free
   conda distribution (on Windows, the x86_64 installer). On Windows, keep the default options. On
   macOS and Linux, answer **yes** when the installer asks whether to initialize conda.
2. **Open a terminal with conda.** On Windows, open **Miniforge Prompt** from the Start menu. On
   macOS and Linux, open a new terminal window.
3. **Create an environment** named ``diive`` and switch to it. Confirm with ``y`` when conda asks:

   .. code-block:: bash

      conda create -n diive python=3.12
      conda activate diive

   The prompt now starts with ``(diive)``. Every following command runs inside this environment.
4. **Install diive** with the desktop app. The download takes a few minutes:

   .. code-block:: bash

      python -m pip install "diive[gui]"

   For the library only, use ``python -m pip install diive``. With ``python -m pip``, the package
   goes into the active environment.
5. **Start the desktop app:**

   .. code-block:: bash

      diive-gui

   The first time, the app opens with the bundled example dataset. Later it reopens the project
   you used last.

**Starting the app later.** Open the terminal (step 2) and run:

.. code-block:: bash

   conda activate diive
   diive-gui

**Starting the desktop app (GUI) from your own Python script.** Put the call under a main guard:

.. code-block:: python

   from diive.gui import launch

   if __name__ == "__main__":
       launch()

Some tabs calculate in a separate background process. This process imports your script again
when it starts. Without the guard, the process runs the script again and opens a second window.

**Updating to the latest release.**

.. code-block:: bash

   conda activate diive
   python -m pip install --upgrade "diive[gui]"

**Removing the environment.** This deletes the environment and all its packages:

.. code-block:: bash

   conda deactivate
   conda env remove -n diive

Install diive with pip, also in a conda environment. Install more packages in this environment
with pip too. If you install the same packages with conda after diive, conda can replace the
versions that diive needs. The diive package on conda-forge is old, so do not install diive with
``conda install``.

Optional components
===================

``pip install diive`` installs the library and everything it needs for processing and plotting:
pandas, NumPy, scikit-learn, XGBoost, SHAP, statsmodels, matplotlib, seaborn, Bokeh, PyArrow and a
few smaller packages. This is sufficient to use diive in scripts. The other parts are optional:

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Install
     - Contains
   * - ``diive``
     - The library only
   * - ``"diive[gui]"``
     - The library and the desktop app (PySide6, plus PyVista and VTK for the 3-D views; large download)
   * - ``"diive[db]"``
     - Adds access to InfluxDB v2 databases (``influxdb-client``)
   * - ``"diive[all]"``
     - All of the above, plus JupyterLab for the database notebooks
   * - ``"diive[mcp]"``
     - Adds the local MCP server ``diive-mcp``. With it, an AI assistant can look at data files,
       check and run site files and read the results (not part of ``all``). See
       :doc:`ai_assistants`.

Keep the double quotes around names with brackets. Some shells need them.

For now, the InfluxDB connection is for internal use in our working group. The group keeps its
measurements in an InfluxDB v2 database. These parts use the connection: the library
(``InfluxIO``), the **File > Database** tabs of the app (also the meteo screening of database
data) and the database notebooks in ``notebooks/``. Without the connection, the app does not
show the **File > Database** menu. The Windows app from the releases does not include it.

Working group setup
===================

Members of our working group need the desktop app with the database tabs and JupyterLab for the
database notebooks. ``diive[all]`` installs both. Install conda and open a terminal with conda
as in steps 1 and 2 of *Library and desktop app with conda* above, then run:

.. code-block:: bash

   conda create -n diive python=3.12
   conda activate diive
   python -m pip install "diive[all]"

In this environment, ``diive-gui`` starts the app with **File > Database**, and ``jupyter lab``
starts JupyterLab.

The notebooks are in the ``notebooks/`` folder of the repository and are not part of the pip
package. Get them with Git, or download them from
`GitHub <https://github.com/holukas/diive/tree/main/notebooks>`_:

.. code-block:: bash

   git clone https://github.com/holukas/diive.git
   cd diive/notebooks
   jupyter lab

In each database notebook, set ``DIRCONF`` to your folder with the database configuration.

**Updating.** Run ``python -m pip install --upgrade "diive[all]"`` in the environment, and
``git pull`` in the cloned folder for the newest notebooks.

**Only the app, without Python.** An internal build of the Windows app includes the database
tabs. It is shared within the group and is not on GitHub. It does not include JupyterLab.

Other Python environments
=========================

diive works in any environment with Python 3.12 or 3.13, for example a conda environment you
already use or one made with ``venv``. Activate it and run:

.. code-block:: bash

   python -m pip install "diive[gui]"

A new environment is safer than an existing one. diive needs recent versions of pandas, NumPy
and PyArrow, and pip replaces older versions in the environment.

Jupyter
=======

JupyterLab comes with ``diive[all]`` (see above). Otherwise, install it in the diive environment
and start it there:

.. code-block:: bash

   python -m pip install jupyterlab
   jupyter lab

If you start Jupyter from a different environment, add the diive environment there as a kernel.
Run this in the diive environment, then select **Python (diive)** in Jupyter:

.. code-block:: bash

   python -m pip install ipykernel
   python -m ipykernel install --user --name diive --display-name "Python (diive)"

Newest code from GitHub
=======================

PyPI has the latest release. New code is on GitHub earlier. It goes into the ``indev`` branch
first, and into ``main`` with each merge. To install it into your environment, you need
`git <https://git-scm.com/downloads>`_:

.. code-block:: bash

   python -m pip install "diive[gui] @ git+https://github.com/holukas/diive.git"         # main branch
   python -m pip install "diive[gui] @ git+https://github.com/holukas/diive.git@indev"   # indev branch

Run the same command again to update.

Development setup
=================

To work on the code, run the examples or run the tests, clone the repository. Install it in
editable mode, together with the development tools (tests, linting, documentation, Jupyter).
Then a change to the code has an effect without a new installation. New work is in the
``indev`` branch.

In a conda or other Python environment:

.. code-block:: bash

   git clone https://github.com/holukas/diive.git
   cd diive
   git checkout indev
   python -m pip install --upgrade pip              # --group needs pip 25.1 or newer
   python -m pip install -e ".[all]" --group dev

With `uv <https://docs.astral.sh/uv/>`_, which also installs Python itself:

.. code-block:: bash

   git clone https://github.com/holukas/diive.git
   cd diive
   git checkout indev
   uv sync --all-extras

Both install all parts, also the database tabs and JupyterLab. To also build the Windows app,
use ``uv sync --all-extras --all-groups``. To get the newest code later, use ``git pull``. The
contributing guide on GitHub
(`CONTRIBUTING.md <https://github.com/holukas/diive/blob/main/CONTRIBUTING.md>`_) gives the
tests, the code style and more uv options.

Verifying the installation
==========================

.. code-block:: bash

   python -c "import diive; print(diive.__version__)"

This shows the installed version. To see that the library works, load the example data:

.. code-block:: python

   import diive as dv

   df = dv.load_exampledata_parquet()
   print(f"Loaded {len(df)} records")
   print(df.head())

Common problems:

- **The environment is not active.** Run ``conda activate diive`` or activate your own
  environment. With uv, put ``uv run`` in front of the command.
- **pip installs an old diive version or finds none.** The environment has a Python version other
  than 3.12 or 3.13. Check with ``python --version`` and create a new environment with
  ``python=3.12``.
- **No module named 'PySide6' when starting the app.** The desktop app was not installed. Install
  ``"diive[gui]"``.
- **diive-gui is not found.** Start the app with ``python -m diive.gui._cli``.

Next steps
==========

After the installation, read :ref:`Getting Started <getting_started>` or look at the
:ref:`Example Gallery <examples_gallery>`. To run the flux post-processing chain from a site
file, read :doc:`command_line`.
