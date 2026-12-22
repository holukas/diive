"""
POSTPROCESSINGCHAIN.SUMMARY: SHORT SUMMARY PER LEVEL
====================================================

Short summary of each level of a chain run, from its run record only.

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

from diive.flux.postprocessingchain.record import _GAPFILL_NAMES, _OUTLIER_NAMES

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
    """``2021: 8.72 (range a to b), 2022: ...``, ``*`` for incomplete years."""
    parts = []
    for year, y in (b.get('years') or {}).items():
        text = f"{year}: {_sum(y.get('median'))}"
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
            years = [f"{y} R2 {_score(v.get('r2'))}, RMSE {_score(v.get('rmse'))}, "
                     f"n {v.get('n_test', '-')}" for y, v in (s.get('years') or {}).items()]
            text = f"{label} {'; '.join(years)}"
            a = s.get('all')
            if a:
                text += (f"; all years RMSE {_score(a.get('rmse'))}, bias {_score(a.get('bias'))}, "
                         f"n {a.get('n_test')}")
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
        if not summary:
            lines.append("  No level ran.")
        if any(' *' in text for _, text in summary):
            lines.append("  * Incomplete year or missing records.")
        blocks.append('\n'.join(lines))
    return '\n\n'.join(blocks)
