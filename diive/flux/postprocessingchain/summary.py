"""
POSTPROCESSINGCHAIN.SUMMARY: SHORT SUMMARY PER LEVEL
====================================================

Short summary of each level of a chain run, the main results of a run and the
main changes between two runs, from the run records only.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

from statistics import median

from diive.flux.postprocessingchain.record import (
    _GAPFILL_NAMES,
    _OUTLIER_NAMES,
    _change_text,
    compare_records,
    read_records,
)

_VARIANT_NAMES = {'nt_of': 'nighttime ONEFlux', 'nt_rp': 'nighttime REddyProc',
                  'nt_dv': 'nighttime diive', 'dt_of': 'daytime ONEFlux',
                  'dt_rp': 'daytime REddyProc', 'dt_dv': 'daytime diive'}


def _share(n: int | None, total: int | None) -> str:
    return f" ({n / total:.1%})" if n is not None and total else ''


def _num(value) -> str:
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def _records(n) -> str:
    return f"{n} record" + ('' if n == 1 else 's')


def _window(window, r: dict) -> str:
    """Window in records, in days where it is a whole number of days."""
    minutes = (r.get('site') or {}).get('time_resolution_minutes')
    if isinstance(window, int) and minutes:
        days = window * minutes / 1440
        if days == int(days):
            return f"{days:g} day" + ('' if days == 1 else 's')
    return _records(window) if isinstance(window, int) else str(window)


def _sum(value) -> str:
    return '-' if value is None else f"{value:,.2f}"


def _main(y: dict):
    """The main sum of a year, the median in a record of an older version."""
    return y.get('main', y.get('median'))


def _level2(r: dict) -> str:
    rec = r.get('records') or {}
    total, kept = rec.get('total'), rec.get('L2')
    out = []
    tests = r.get('quality_tests') or []
    if tests:
        out.append(f"Quality tests: {', '.join(tests)}.")
    site = r.get('site') or {}
    day, night = site.get('daytime_accept_qcf_below'), site.get('nighttime_accept_qcf_below')
    if day is not None and night is not None:
        out.append(f"Kept QCF below {day} (day) and {night} (night)." if day != night
                   else f"Kept QCF below {day}.")
    if kept is not None:
        out.append(f"Kept {kept} of {_records(total)}{_share(kept, total)}.")
    out += _rejections(r.get('quality_rejections'))
    return ' '.join(out)


def _day_night(c: dict, name: str) -> str:
    """``n`` or ``n (day a, night b)`` for the counts ``name``, ``name_day``, ``name_night``."""
    text = str(c.get(name))
    if f'{name}_day' in c and f'{name}_night' in c:
        text += f" (day {c[f'{name}_day']}, night {c[f'{name}_night']})"
    return text


def _rejections(q: dict | None) -> list[str]:
    """Records failed per Level 2 test and rejected by the QCF."""
    if not q:
        return []
    out = []
    tests = q.get('tests') or {}
    if tests:
        out.append("Failed per test: " + ', '.join(
            f"{name} {_day_night(c, 'fail')}" for name, c in tests.items()) + '.')
    if q.get('rejected') is not None:
        out.append(f"QCF rejected {_day_night(q, 'rejected')} of {q.get('measured')} "
                   f"measured records{_share(q.get('rejected'), q.get('measured'))}.")
    return out


def _level31(r: dict) -> str:
    st = r.get('storage') or {}
    out = []
    if st.get('set_storage_to_zero'):
        out.append("Storage term set to zero.")
    elif st.get('n_set_to_zero'):
        out.append(f"No storage term added, because {st.get('storage_col')} has no values.")
    elif st:
        text = f"Storage term {st.get('storage_col')} added"
        parts = []
        if st.get('gapfill_storage_term'):
            parts.append(f"{_records(st.get('n_filled', 0))} filled")
        if st.get('screen_storage_outliers'):
            n, n_int = st.get('n_outliers', 0), st.get('n_interpolated', 0)
            parts.append(f"{_records(n)} with storage outliers removed"
                         + (f", {n_int} of them interpolated" if n else ''))
        if st.get('screen_storage_term'):
            parts.append(f"{_records(st.get('n_screened', 0))} with spikes replaced")
        if st.get('concentration_col'):
            parts.append(f"{_records(st.get('n_discarded', 0))} discarded after "
                         f"analyser restarts")
        out.append(text + (f" ({', '.join(parts)})." if parts else "."))
    kept = (r.get('records') or {}).get('L3.1')
    if kept is not None:
        out.append(f"Kept {_records(kept)}.")
    return ' '.join(out)


def _level32(r: dict) -> str:
    rec = r.get('records') or {}
    before, kept = rec.get('L3.1'), rec.get('L3.2')
    o = r.get('outliers') or {}
    out = []
    names = [_OUTLIER_NAMES.get(t, t) for t in o.get('tests', [])]
    if names:
        out.append(f"Tests: {', '.join(names)}.")
    al = o.get('absolute_limits')
    if al:
        out.append(f"{al['fluxcol']} limits {_num(al['min'])} to {_num(al['max'])}: "
                   f"{_records(al['n_removed'])} removed.")
    h = o.get('hampel')
    if h is not None:
        day, night = h.get('n_sigma_daytime'), h.get('n_sigma_nighttime')
        sigma = _num(day) if day == night else f"{_num(day)} (day), {_num(night)} (night)"
        out.append(f"Hampel window {_window(h.get('window_length'), r)}, n_sigma {sigma}.")
    st = o.get('spike_test')
    if st:
        sizes = ', '.join(f"{k} SD {v:.0%}" for k, v in (st.get('by_size') or {}).items())
        out.append(f"Spike test: {st['n_found']} of {st['n_spikes']} synthetic spikes found "
                   f"({st['n_found'] / st['n_spikes']:.0%}" + (f"; {sizes}" if sizes else '')
                   + f"), {_records(st['removed_real'])} of the real data removed.")
    fluxcol = (r.get('site') or {}).get('fluxcol')
    manual = [d for d in r.get('decisions') or [] if d.get('variable') == fluxcol]
    if manual:
        n = sum(d.get('n_records') or 0 for d in manual)
        out.append(f"Manual removals: {len(manual)} period(s), {_records(n)} with data.")
    if before is not None and kept is not None:
        out.append(f"Removed {_records(before - kept)}{_share(before - kept, before)}. "
                   f"Kept {_records(kept)}.")
    elif kept is not None:
        out.append(f"Kept {_records(kept)}.")
    return ' '.join(out)


def _threshold(value) -> str:
    """CUT: one value. VUT: ``{year: value}``."""
    if isinstance(value, dict):
        return ', '.join(f"{y}: {_num(v)}" for y, v in value.items())
    return _num(value)


def _main_labels(r: dict) -> list:
    u = r.get('ustar') or {}
    labels = u.get('main_labels')
    if labels:
        return list(labels)
    return list((r.get('records') or {}).get('L3.3') or {})


def _level33(r: dict) -> str:
    u = r.get('ustar') or {}
    rec = r.get('records') or {}
    total, kept = rec.get('total'), rec.get('L3.3') or {}
    out = []
    det = u.get('detection')
    if det is not None:
        out.append(f"Thresholds detected (mode {det.get('mode')}, {det.get('n_iter')} draws).")
    elif u.get('flux'):
        out.append(f"Thresholds of {u['flux']}.")
    elif u.get('source') == 'given':
        out.append("Thresholds given.")
    ttype = u.get('threshold_type')
    if ttype:
        out.append(f"Type: {ttype.upper() if ttype in ('cut', 'vut') else ttype}.")
    thresholds = u.get('thresholds') or {}
    parts = []
    for label in _main_labels(r):
        text = label
        if label in thresholds:
            text += f" u* {_threshold(thresholds[label])} m s-1"
        if label in kept:
            text += f", kept {_records(kept[label])}{_share(kept[label], total)}"
        parts.append(text)
    if parts:
        out.append('. '.join(parts) + '.')
    n_ref = u.get('n_reference_versions')
    if n_ref:
        out.append(f"Also {n_ref} REF versions.")
    if u.get('nighttime_only'):
        out.append("Filter applied to nighttime records only.")
    return ' '.join(out)


def _year_sums(b: dict) -> str:
    """``2021: 8.72 (range a to b), 2022: ...``, ``*`` for incomplete years.
    The sum is the one of the main u* scenario."""
    parts = []
    for year, y in (b.get('years') or {}).items():
        text = f"{year}: {_sum(_main(y))}"
        if y.get('n', 1) > 1 and y.get('min') != y.get('max'):
            text += f" (range {_sum(y.get('min'))} to {_sum(y.get('max'))})"
        if not y.get('complete', True):
            text += ' *'
        parts.append(text)
    return ', '.join(parts)


_SPLIT_NAMES = {'gaps': 'artificial gaps', 'random': 'random records'}


def _score(value) -> str:
    return f"{value:.3g}" if isinstance(value, (int, float)) else '-'


def _scores(r: dict, labels: list) -> list[str]:
    """Held-out test scores of the ML methods for the scenarios in ``labels``."""
    out = []
    for method, m in (r.get('gapfilling_scores') or {}).items():
        scenarios = m.get('scenarios') or {}
        parts = []
        for label in [k for k in labels if k in scenarios] or list(scenarios)[:1]:
            s = scenarios[label]
            a = s.get('all')
            # The model of a year also uses its neighbouring years, so the test records of
            # the years overlap. With the scores of all years, only their number is shown.
            years = [f"{y} R2 {_score(v.get('r2'))}, RMSE {_score(v.get('rmse'))}"
                     + ('' if a else f", n {v.get('n_test', '-')}")
                     for y, v in (s.get('years') or {}).items()]
            text = f"{label} {'; '.join(years)}"
            if a:
                text += (f"; all years RMSE {_score(a.get('rmse'))}, bias {_score(a.get('bias'))}, "
                         f"{a.get('n_test')} test records")
            parts.append(text)
        split = _SPLIT_NAMES.get(m.get('test_split'), m.get('test_split'))
        if parts:
            out.append(f"{_GAPFILL_NAMES.get(method, method)} test scores ({split}): "
                       f"{'. '.join(parts)}.")
    return out


def _level41(r: dict) -> str:
    g = r.get('gapfilling') or {}
    main = r.get('gapfill_main')
    out = []
    if main:
        name = _GAPFILL_NAMES.get(main, main)
        if main == 'mds' and 'mds' in g:
            name += f" (mode {g['mds'].get('mode')})"
        out.append(f"Main method: {name}.")
    others = [_GAPFILL_NAMES.get(m, m) for m in g if m != main]
    if others:
        out.append(f"For comparison: {', '.join(others)}.")
    rec = r.get('records') or {}
    total, kept = rec.get('total'), rec.get('L3.3') or {}
    labels = [k for k in _main_labels(r) if k in kept]
    ref = (r.get('ustar') or {}).get('reference')
    if ref and ref.get('scenario') in kept and ref.get('scenario') not in labels:
        labels.append(ref['scenario'])
    if total and labels:
        gaps = [f"{k} {total - kept[k]} of {total}{_share(total - kept[k], total)}"
                for k in labels]
        out.append(f"Gaps to fill: {', '.join(gaps)}.")
    if ref:
        out.append(f"{ref.get('label')} is {ref.get('scenario')} "
                   f"(percentile {_num(ref.get('percentile'))}).")
    for method, f in (r.get('fallback') or {}).items():
        out.append(f"{_GAPFILL_NAMES.get(method, method)} filled {_records(f['n'])} of "
                   f"{f['scenario']} only from the timestamp, because a driver is missing there.")
    out += _scores(r, labels)
    outname = (r.get('site') or {}).get('outname')
    b = (r.get('budget') or {}).get(outname)
    if b:
        out.append(f"Annual {outname} ({b.get('units')}): {_year_sums(b)}.")
        ms = b.get('method_sums') or {}
        years = ms.get('years') or {}
        if any(len(v) > 1 for v in years.values()):
            for year, sums in years.items():
                methods = ', '.join(f"{_GAPFILL_NAMES.get(m, m)} {_sum(v)}"
                                    for m, v in sums.items())
                out.append(f"Annual {outname} {year} per method ({ms.get('scenario')}): "
                           f"{methods}.")
    return ' '.join(out)


def _windows(w: dict | None, labels: list, kind: str) -> list[str]:
    """Fit windows per year: accepted, rejected and skipped, and the days
    removed after a broken fit."""
    if not w:
        return []
    out = []
    for label in [k for k in labels if k in w] or list(w)[:1]:
        parts = []
        for year, y in w[label].items():
            text = str(year)
            if 'windows' in y:
                text += (f" {y['accepted']} of {y['windows']} accepted, {y['rejected']} rejected, "
                         f"{y['skipped']} skipped")
            removed = y.get('removed_days')
            if removed:
                days = ', '.join(f'{b}-{e}' for b, e in removed)
                text += f" (days removed after a broken fit: {days})"
            if text != str(year):
                parts.append(text)
        if parts:
            out.append(f"{kind} {label}: {'; '.join(parts)}.")
    return out


def _level42(r: dict) -> str:
    p = r.get('partitioning') or {}
    out = []
    for variant, v in p.items():
        text = _VARIANT_NAMES.get(variant, variant)
        n = len(v.get('scenarios') or [])
        text += f", {n} u* scenario{'s' if n != 1 else ''}"
        if v.get('gapfill_method'):
            text += f", from {_GAPFILL_NAMES.get(v['gapfill_method'], v['gapfill_method'])}"
        if v.get('reference'):
            text += f", REF {v['reference']}"
        out.append(f"Variant {text}.")
        kind = 'E0 windows' if variant.startswith('nt_') else 'Light-response windows'
        out += _windows((r.get('partitioning_windows') or {}).get(variant), _main_labels(r),
                        kind)
    budget = r.get('budget') or {}
    for var in ('GPP', 'RECO'):
        b = budget.get(var)
        if b:
            out.append(f"Annual {var} ({b.get('units')}): {_year_sums(b)}.")
    return ' '.join(out)


_LEVELS = {'L2': _level2, 'L3.1': _level31, 'L3.2': _level32, 'L3.3': _level33,
           'L4.1': _level41, 'L4.2': _level42}


def level_summary(record: dict) -> list[tuple[str, str]]:
    """Short summary of each level that ran, from a run record.

    The summary uses only the numbers in the record. A value that is not in
    the record is left out. An annual sum marked with ``*`` is from an
    incomplete year or a year with missing records.

    Args:
        record: Run record of one flux, see
            :func:`~diive.flux.postprocessingchain.record.run_record`.

    Returns:
        ``[(level, text), ...]`` in level order, one entry per level that ran.
    """
    out = []
    for level in record.get('levels') or []:
        func = _LEVELS.get(level)
        if func is not None:
            out.append((level, func(record) or 'Ran.'))
    return out


#: Short name of each level.
LEVEL_NAMES = {'L2': 'quality tests', 'L3.1': 'storage term', 'L3.2': 'outliers',
               'L3.3': 'u* filter', 'L4.1': 'gap-filling', 'L4.2': 'partitioning'}


def level_line(data, level: str) -> str:
    """The result of a level, for the one line per level of a run.

    Args:
        data: The ``FluxLevelData`` after the level.
        level: The level, for example ``'L3.3'``.

    Returns:
        For example ``'8781 kept'``. The numbers are records of the flux. After
        Level 3.3 there is one number per u* scenario, without the 40 versions
        for the REF.
    """
    levels = data.levels
    if level in ('L2', 'L3.1', 'L3.2'):
        kept = getattr(levels, f"filteredseries_level{level[1:].replace('.', '')}_qcf").count()
        text = f"{kept} kept"
        if level == 'L2':
            text = f"{kept} of {data.fpc_df[data.meta.fluxcol].count()} records kept"
    elif level == 'L3.3':
        kept = levels.filteredseries_level33_qcf
        scenarios = levels.ustar_scenarios
        labels = [k for k in getattr(scenarios, 'main_labels', None) or kept if k in kept]
        text = ', '.join(f"{k} {kept[k].count()}" for k in labels) + ' kept'
    elif level == 'L4.1':
        main = data.main_gapfill_method()
        methods = [main, *(m for m in levels.level41_methods() if m != main)]
        text = ', '.join(_GAPFILL_NAMES.get(m, m) for m in methods)
    else:
        text = ', '.join(name for v, name in _VARIANT_NAMES.items()
                         if getattr(levels, f'level42_{v}', None))
    return text


def format_summary(records: dict) -> str:
    """Console text of the level summaries of all fluxes, one block per flux.

    Args:
        records: ``{flux: record}``, as :func:`~diive.flux.postprocessingchain.record.read_records`
            returns it.

    Returns:
        Plain text, without Rich markup.
    """
    blocks = []
    for flux, record in records.items():
        outname = (record.get('site') or {}).get('outname')
        head = f"Summary per level: {flux}" + (f" ({outname})" if outname and outname != flux
                                               else '')
        summary = level_summary(record)
        lines = [head] + [f"  {level:<5} {text}" for level, text in summary]
        if record.get('out_of_date'):
            lines.insert(1, f"  WARNING: out of date: {record['out_of_date']['reason']}.")
        if not summary:
            lines.append("  No level ran.")
        if any(' *' in text for _, text in summary):
            lines.append("  * Incomplete year or missing records.")
        blocks.append('\n'.join(lines))
    return '\n\n'.join(blocks)


def _columns(rows: list) -> list[str]:
    """Rows of cells as lines with aligned columns."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return ['  '.join(f"{cell:<{w}}" for cell, w in zip(row, widths, strict=True)).rstrip()
            for row in rows]


_INCOMPLETE = "* Incomplete year or missing records. This is not an annual sum."


def _basis(b: dict) -> str:
    """The member of the main sum and the results that the range of a budget is from."""
    levels = b.get('levels') or {}
    scenarios, variants = levels.get('ustar') or [], levels.get('partitioning') or []
    parts = [f"{len(v)} {name}" for v, name in ((scenarios, 'u* scenarios'),
                                                (variants, 'partitioning variants')) if len(v) > 1]
    spread = ' and '.join(parts)
    main = b.get('main_member')
    if not main:  # a record of an older version
        text = f"median (range) of {spread}" if parts else ''
        if len(scenarios) == 1:
            text += (', ' if text else '') + f"u* scenario {scenarios[0]}"
        return text
    text = f"u* scenario {main.get('ustar')}"
    if len(variants) > 1:
        text += f", {_VARIANT_NAMES.get(main['partitioning'], main['partitioning'])}"
    return text + (f" (range of {spread})" if parts else '')


def _share_range(counts: list, total: int, main: int | None = None) -> str:
    """Share of ``total`` of the main u* scenario (else the median) and the
    range, for the counts of the u* scenarios."""
    text = f"{(median(counts) if main is None else main) / total:.1%}"
    if min(counts) != max(counts):
        text += f" ({min(counts) / total:.1%} to {max(counts) / total:.1%})"
    return text


def _sums_rows(budget: dict) -> list[list[str]]:
    """The sums per year of all variables of a budget, with a header row."""
    years = dict.fromkeys(y for b in budget.values() for y in b.get('years') or {})
    rows = [['Year', *(f"{var} ({b.get('units')})" for var, b in budget.items())]]
    for year in years:
        values = [(b.get('years') or {}).get(year) or {} for b in budget.values()]
        row = [year + ('' if all(y.get('complete', True) for y in values) else ' *')]
        for y in values:
            cell = _sum(_main(y))
            if y.get('n', 1) > 1 and y.get('min') != y.get('max'):
                cell += f" ({_sum(y.get('min'))} to {_sum(y.get('max'))})"
            row.append(cell)
        rows.append(row)
    return rows


def _short_years_text(r: dict) -> list[str]:
    """A sentence about the years with less than one day of records."""
    short = r.get('short_years') or {}
    if not short or not r.get('budget'):
        return []
    text = ' and '.join(f"{_records(n)} of {y}" for y, n in short.items())
    return [f"The data also have {text}, less than one day. There is no sum for it."]


def _sum_notes(r: dict) -> list[str]:
    """Sentences about sums of GPP and RECO that do not fit to the sum of NEE, and
    the sums of their REF."""
    budget = r.get('budget') or {}
    if 'GPP' not in budget:
        return []
    out = []
    outname = (r.get('site') or {}).get('outname')
    variant = str((budget['GPP'].get('main_member') or {}).get('partitioning') or '')
    empty = r.get('unfilled') or {}
    n = max(empty.get('GPP', 0), empty.get('RECO', 0)) - empty.get(outname, 0)
    if n > 0:
        out.append(f"GPP and RECO have no value for {_records(n)} for which {outname} has one, "
                   f"because a driver is missing. Do not compare these sums.")
    if variant.startswith('dt_'):
        out.append(f"The daytime method calculates GPP and RECO with a model, so {outname} is not "
                   f"RECO minus GPP.")
    method = ((r.get('partitioning') or {}).get(variant) or {}).get('gapfill_method')
    main = r.get('gapfill_main')
    if method and main and method != main:
        out.append(f"GPP and RECO are from the {outname} gap-filled with "
                   f"{_GAPFILL_NAMES.get(method, method)}, and the sum of {outname} is from "
                   f"{_GAPFILL_NAMES.get(main, main)}.")
    for ref in (r.get('reference_sums') or {}).values():
        sums = '; '.join(f"{year} GPP {_sum(y.get('GPP'))}, RECO {_sum(y.get('RECO'))}"
                         for year, y in ref['years'].items())
        out.append(f"REF of GPP and RECO ({ref['units']}): {sums}. These are the columns "
                   f"{' and '.join(ref['columns'].values())} in results.csv. As in ONEFlux, they "
                   f"have their own selection. GPP and RECO in the table are from the u* scenario "
                   f"of {outname}.")
    return out


def _bad_months(r: dict) -> list[str]:
    """A sentence about the months with many values outside the limits."""
    from diive.flux.postprocessingchain.levels.level32 import bad_months_text
    text = bad_months_text((r.get('site') or {}).get('fluxcol'), r.get('bad_months') or {})
    return [f"WARNING: {text}"] if text else []


def results_blocks(r: dict) -> list:
    """The main results of one flux for the start of the report: the sums per
    year and the records that each level kept.

    Args:
        r: Run record of one flux.

    Returns:
        Report blocks, see ``diive.flux.postprocessingchain.site``.
    """
    blocks = []
    budget = r.get('budget') or {}
    if budget:
        rows = _sums_rows(budget)
        by_basis = {}
        for var, b in budget.items():
            by_basis.setdefault(_basis(b), []).append(var)
        basis = '; '.join(f"{', '.join(names)}: {text}" for text, names in by_basis.items() if text)
        blocks += [('p', f"Sums per year ({basis})." if basis else 'Sums per year.'),
                   ('grid', (rows[0], rows[1:]))]
        if any(row[0].endswith('*') for row in rows[1:]):
            blocks.append(('p', _INCOMPLETE))
        blocks += [('p', text) for text in _sum_notes(r) + _short_years_text(r)]
    elif 'L4.1' in (r.get('levels') or []):
        outname = (r.get('site') or {}).get('outname')
        blocks.append(('p', f"No sum per year. diive does not know the unit of {outname}."))
    blocks += [('p', text) for text in _bad_months(r)]
    rec = r.get('records') or {}
    total = rec.get('total')
    rows = [['All records', str(total), '']]
    measured = (r.get('quality_rejections') or {}).get('measured')
    if measured is not None:
        rows.append(['Measured', str(measured), _percent(measured, total)])
    for level in r.get('levels') or []:
        kept = rec.get(level)
        name = f"After {level} ({LEVEL_NAMES[level]})"
        if isinstance(kept, dict):
            rows += [[f"{name}, {k}", str(kept[k]), _percent(kept[k], total)]
                     for k in _main_labels(r) if kept.get(k) is not None]
        elif kept is not None:
            rows.append([name, str(kept), _percent(kept, total)])
    blocks += [('p', 'Records with a flux value:'), ('grid', (['', 'Records', 'Share'], rows))]
    return blocks


def _percent(n: int, total: int | None) -> str:
    return f"{n / total:.1%}" if total else ''


def _flux_results(r: dict) -> list[str]:
    """Sums per year and measured records of one flux. Before Level 4.1 the
    records that the last level kept."""
    rec = r.get('records') or {}
    total, kept = rec.get('total'), rec.get('L3.3') or {}
    levels = r.get('levels') or []
    last = levels[-1] if levels else None
    if last not in ('L4.1', 'L4.2'):
        if last == 'L3.3':
            text = ', '.join(f"{k} {kept[k]}{_share(kept[k], total)}"
                             for k in _main_labels(r) if k in kept)
        else:
            text = f"{rec.get(last)}{_share(rec.get(last), total)}"
        return [f"Kept after {last}, of {_records(total)}: {text}."] if last else []

    out = []
    outname = (r.get('site') or {}).get('outname')
    budget = r.get('budget') or {}
    if budget:
        by_basis = {}
        for var, b in budget.items():
            by_basis.setdefault(_basis(b), []).append(var)
        out += [f"{', '.join(names)}: {basis}" for basis, names in by_basis.items() if basis]
        out += _columns(_sums_rows(budget)) + _sum_notes(r) + _short_years_text(r)
    else:
        out.append(f"No sum per year. diive does not know the unit of {outname}.")
    # The same u* scenarios as for the sums
    labels = ((budget.get(outname) or {}).get('levels') or {}).get('ustar') or _main_labels(r)
    counts = [kept[k] for k in labels if kept.get(k) is not None]
    if counts and total:
        main = ((budget.get(outname) or {}).get('main_member') or {}).get('ustar')
        out.append(f"Records kept after L3.3: {_share_range(counts, total, kept.get(main))} of "
                   f"{_records(total)}.")
    out += _bad_months(r)
    return out


def format_results(records: dict, report=None, command: str | None = None, table=None,
                   log=None) -> str:
    """Console text at the end of a run: the main results per flux, the file
    to open first and the next command.

    After Level 4.1 the text gives the sum per year of the gap-filled flux,
    and after Level 4.2 also of GPP and RECO. The value is the one of the main u*
    scenario (the REF or the 50th percentile), as in the report. The range over the
    u* scenarios (and the partitioning variants) is in parentheses. A year with
    ``*`` is not complete. The records kept after Level 3.3 are those that all
    tests and the u* filter kept, as a share of all records.
    Before Level 4.1 the text gives the records that the last level kept.

    Args:
        records: ``{flux: record}``, as :func:`~diive.flux.postprocessingchain.record.read_records`
            returns it.
        report: Path of the report. ``None``: not shown.
        command: The next command. ``None``: not shown.
        table: Path of the CSV file with the results. ``None``: not shown.
        log: Path of the log of the run. ``None``: not shown.

    Returns:
        Plain text, without Rich markup.
    """
    lines = ['Results']
    for flux, record in records.items():
        lines += [f"  {flux}", *(f"    {line}" for line in _flux_results(record))]
    if any(not y.get('complete', True) for r in records.values()
           for b in (r.get('budget') or {}).values() for y in (b.get('years') or {}).values()):
        lines.append(f"  {_INCOMPLETE}")
    if report is not None:
        lines.append(f"Open first: {report}")
    if table is not None:
        lines.append(f"Results as a table: {table}")
    if log is not None:
        lines.append(f"Log of the run: {log}")
    if command:
        lines.append(f"Next: {command}")
    return '\n'.join(lines)


# Parts of the run record that the user or the computer gives, in the order of format_diff.
_GIVEN = ('record', 'preset', 'config', 'roles', 'site', 'input', 'decisions', 'inputs',
          'software')


def _given_text(c) -> str | None:
    """A change of a setting, an input file or a version as text. None for a
    change of a result."""
    part, _, name = c.key.partition('.')
    if part not in _GIVEN:
        return None
    where = 'only in the new run' if c.old is None else 'only in the old run'
    if part == 'record':
        return where
    if part == 'inputs':
        return f"input {name}: " + (where if None in (c.old, c.new) else 'content changed')
    if part == 'decisions':
        old, new = ([{k: v for k, v in d.items() if k != 'n_records'} for d in value or []]
                    for value in (c.old, c.new))
        # The number of records that a decision changed is a result
        return None if old == new else f"decisions changed ({len(old)} -> {len(new)})"
    return _change_text(c)


def _sum_changes(old: dict, new: dict) -> tuple[list, bool]:
    """Table rows of the sums per year that changed, and if one of them is
    from an incomplete year."""
    rows, incomplete = [], False
    for flux in [f for f in old if f in new]:
        a, b = old[flux].get('budget') or {}, new[flux].get('budget') or {}
        for var in dict.fromkeys([*a, *b]):
            ya, yb = ((x.get(var) or {}).get('years') or {} for x in (a, b))
            for year in sorted({*ya, *yb}):
                before, after = ((y.get(year) or {}) for y in (ya, yb))
                # An older record has only the median: compare the same number
                key = 'main' if all('main' in y for y in (before, after) if y) else 'median'
                v, w = before.get(key), after.get(key)
                if v == w:
                    continue
                part = not (before.get('complete', True) and after.get('complete', True))
                incomplete |= part
                change = ['-', '-']
                if v is not None and w is not None:
                    change = [f"{w - v:+,.2f}", f"{(w - v) / abs(v):+.1%}" if v else '-']
                rows.append([flux, var, year + (' *' if part else ''),
                             (b.get(var) or a.get(var)).get('units') or '', _sum(v), _sum(w),
                             *change])
    return rows, incomplete


def format_diff(old, new) -> str:
    """The main changes between two runs: the changed settings, input files and
    software versions, then the sums per year that changed (the main u* scenario,
    as in the report), then the number of other changes.

    :func:`~diive.flux.postprocessingchain.record.format_changes` gives each change.

    Args:
        old: First run, as for :func:`~diive.flux.postprocessingchain.record.read_records`.
        new: Second run.

    Returns:
        Plain text, without Rich markup. ``No changes.`` for equal runs.
    """
    old, new = read_records(old), read_records(new)
    changes = compare_records(old, new)
    if not changes:
        return 'No changes.'
    given = {}  # text -> fluxes, because most input and version changes are for all fluxes
    texts = [(c, text) for c in changes if (text := _given_text(c)) is not None]
    for c, text in sorted(texts, key=lambda x: _GIVEN.index(x[0].key.split('.')[0])):
        given.setdefault(text, []).append(c.flux)
    lines = ['Changed settings, input files and versions']
    lines += [f"  {', '.join(fluxes)}  {text}" for text, fluxes in given.items()] or ['  None']

    rows, incomplete = _sum_changes(old, new)
    has_main = all(b.get('main_member') for r in (*old.values(), *new.values())
                   for b in (r.get('budget') or {}).values())
    basis = 'main u* scenario' if has_main else 'median of the u* scenarios'
    lines += ['', f"Changed sums per year ({basis})"]
    if rows:
        head = ['Flux', 'Variable', 'Year', 'Unit', 'Old', 'New', 'Difference', 'Percent']
        lines += [f"  {line}" for line in _columns([head, *rows])]
        if incomplete:
            lines.append(f"  {_INCOMPLETE}")
    elif any(r.get('budget') for r in (*old.values(), *new.values())):
        lines.append('  None')
    else:
        lines.append('  The runs have no sums per year. They need Level 4.1.')

    n = len(changes) - len(texts) - len(rows)
    if n:
        lines += ['', f"{n} other change{'' if n == 1 else 's'}. Use --all to show "
                      f"{'it' if n == 1 else 'them'}."]
    return '\n'.join(lines)
