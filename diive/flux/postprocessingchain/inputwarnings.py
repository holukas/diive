"""
POSTPROCESSINGCHAIN.INPUTWARNINGS: SIGNS OF WRONG INPUT DATA
============================================================

Checks of the input data of one flux that do not stop a run, but show that its
results can be wrong: drivers with many missing records or impossible values,
and a storage term with few or no values. ``diive fluxchain check`` and
``diive fluxchain run`` show the texts as ``WARNING``.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import pandas as pd

#: Largest share of missing records of a gap-filled driver without a warning.
MISSING_SHARE = 0.05

#: Lowest and highest possible value of the drivers, in the units of the chain.
#: Values outside are errors or codes for missing values, for example -7999.
DRIVER_LIMITS = {'ta': (-90, 60), 'sw_in': (-50, 1800), 'vpd': (-1, 15)}


def input_warnings(data, prep: dict) -> list[str]:
    """All warnings about the input data of one flux.

    Args:
        data: Container from ``init_flux_data``.
        prep: Result of ``prepare_chain``.
    """
    return storage_warnings(data, prep) + driver_warnings(data, prep)


def driver_fields(prep: dict) -> list[tuple[str, str, str]]:
    """The driver settings that the run uses, as ``(field, kind, step)``.

    Args:
        prep: Result of ``prepare_chain``.
    """
    c, levels = prep['config'], prep['levels']
    out = []
    if 'L4.1' in levels and c.gapfill_mds:
        out += [(f, k, 'gap-filling') for f, k in (
            ('mds_swin', 'sw_in'), ('mds_ta', 'ta'), ('mds_vpd', 'vpd'))]
    if 'L3.3' in levels and c.ustar_detection_mode == 'bootstrap':
        out += [(f, k, 'u* detection') for f, k in (
            ('ustar_bootstrap_ta_col', 'ta'), ('ustar_bootstrap_swin_col', 'sw_in'))]
    if prep['partitioning']:
        out += [(f, k, 'partitioning') for f, k in (
            ('partition_ta', 'ta'), ('partition_sw_in', 'sw_in'), ('partition_ta_f', 'ta'),
            ('partition_sw_in_f', 'sw_in'), ('partition_vpd_f', 'vpd'))]
    return out


def driver_warnings(data, prep: dict) -> list[str]:
    """Drivers with values that are not possible, and drivers of the gap-filling
    and the partitioning with many missing records.

    A driver with measured values only (``partition_ta``, u* detection) can have
    missing records, so only its values are checked.

    Args:
        data: Container from ``init_flux_data``.
        prep: Result of ``prepare_chain``.

    Returns:
        One text per column and problem.
    """
    from diive.flux.postprocessingchain.roles import CHAIN_UNITS
    c, full = prep['config'], data.full_df
    kinds, complete = {}, {}  # column -> kind of quantity, column -> steps that need all records
    for m in data.meta.roles:
        kinds[m.chain_column] = m.role.removesuffix('_f')
    ml = 'L4.1' in prep['levels'] and (c.gapfill_rf or c.gapfill_xgb or c.gapfill_xgb_wetnight)
    if ml:
        for col in c.gapfilling_features or ():
            complete.setdefault(col, []).append('gap-filling')
    for field, kind, step in driver_fields(prep):
        col = getattr(c, field)
        if not col:
            continue
        if not (field == 'partition_vpd_f' and not c.partition_vpd_in_kpa):
            kinds.setdefault(col, kind)
        if field.startswith('mds_') or field.endswith('_f'):
            steps = complete.setdefault(col, [])
            if step not in steps:
                steps.append(step)
    out = []
    for col, kind in kinds.items():
        if col not in full.columns or kind not in DRIVER_LIMITS:
            continue
        lo, hi = DRIVER_LIMITS[kind]
        values = pd.to_numeric(full[col], errors='coerce').dropna()
        wrong = values[(values < lo) | (values > hi)]
        if len(wrong):
            unit = CHAIN_UNITS[kind]
            out.append(f"{col}: {len(wrong)} of {len(values)} values are not possible (outside "
                       f"{lo} to {hi} {unit}), for example {wrong.iloc[0]:g}. Check the unit in "
                       f"[roles], or remove the values from the input.")
    for col, steps in complete.items():
        if col not in full.columns:
            continue
        n = int(full[col].isna().sum())
        if n == len(full) or n <= MISSING_SHARE * len(full):  # no values: see data_problems
            continue
        effect = []
        if 'gap-filling' in steps:
            effect.append("the gap-filling of the flux is less accurate")
        if 'partitioning' in steps:
            effect.append("GPP and RECO have no values")
        out.append(f"{col}: {n} of {len(full)} records are missing ({n / len(full):.0%}). There, "
                   f"{' and '.join(effect)}. Use a gap-filled column for this driver.")
    return out


def storage_warnings(data, prep: dict) -> list[str]:
    """A storage term without values, or without values for many flux records.

    Args:
        data: Container from ``init_flux_data``.
        prep: Result of ``prepare_chain``.
    """
    from diive.flux.postprocessingchain.levels.level31 import level31_storage_col
    c, full, flux = prep['config'], data.full_df, data.meta.fluxcol
    if 'L3.1' not in prep['levels'] or c.set_storage_to_zero:
        return []
    col = c.storage_col or level31_storage_col(flux)
    if col not in full.columns:
        return []  # prepare_chain stops the run
    measured = full[flux].notna()
    n, n_all = int((measured & full[col].isna()).sum()), int(measured.sum())
    where = f"in [flux.{flux}]"
    if not full[col].notna().any():
        if c.gapfill_storage_term:
            return [f"The storage term {col} has no values. The run adds no storage term to "
                    f"{flux}. If this is correct, write set_storage_to_zero = true {where}."]
        return [f"The storage term {col} has no values, and gapfill_storage_term = false. The run "
                f"removes all records of {flux}. Write set_storage_to_zero = true {where}."]
    if n_all and n > 0.5 * n_all:
        effect = ("The run fills them with a rolling median." if c.gapfill_storage_term
                  else "The run removes these records (gapfill_storage_term = false).")
        return [f"The storage term {col} is missing for {n} of {n_all} records of {flux} "
                f"({n / n_all:.0%}). {effect}"]
    return []


def radiation_advice(site, swin: str) -> str:
    """What to check when the measured radiation ``swin`` does not fit the nights.

    Args:
        site: The ``SiteFile``.
        swin: Column of the radiation.
    """
    source = site.derived[swin]['from'] if swin in site.derived else swin
    tables = [s for s in site.sources if not s.columns or source in s.columns]
    if not tables:
        return "Check lat, lon and utc_offset in [site]."
    names = ', '.join(s.where for s in tables)
    return (f"Check the timestamps of the files in {names} first: they must have the UTC offset "
            f"of [site] ({site.utc_offset:+d} h, no summer time), and timestamp_is must be "
            f"correct. Then check lat, lon and utc_offset in [site].")
