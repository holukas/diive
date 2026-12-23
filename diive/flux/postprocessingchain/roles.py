"""
POSTPROCESSINGCHAIN.ROLES: VARIABLE ROLES AND UNITS DECLARED ONCE
=================================================================

A role says which column holds a quantity the chain needs, and in which unit:
u*, air temperature, incoming shortwave radiation and VPD, measured and
gap-filled. Declare the roles once in ``init_flux_data(roles=...)``.
``run_chain`` then fills the empty column fields of ``FluxConfig`` from them,
so the same driver is not named in five settings.

Roles come from a documented naming convention or from your own declaration,
never from the values. :meth:`Roles.fluxnet` is the FLUXNET/ICOS convention.
Columns are matched by name, with or without a position qualifier (``TA`` or
``TA_1_1_1``). The matched columns are printed, so nothing is applied
silently. A unit that is not the unit of the chain is converted once, into a
new column (``VPD_F`` in hPa gives ``VPD_F_kPa``).

Example::

    import diive as dv

    roles = dv.flux.Roles.fluxnet().set(ta_f='TA_1_1_1', sw_in_f='SW_IN_1_1_1',
                                        vpd_f=('VPD_T1_47_1_gfXG', 'hPa'))
    data = dv.flux.init_flux_data(df, fluxcol='FC', site_lat=47.48, site_lon=8.36,
                                  utc_offset=1, roles=roles)
    data = dv.flux.run_chain(data, dv.flux.FluxConfig(fluxcol='FC', ustar_thresholds=[0.1]))

Part of the diive library: https://github.com/holukas/diive
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Iterable, Mapping

from diive.core.utils.names import did_you_mean

#: Kind of quantity per role. The kind sets the unit of the chain and the
#: units a column may be declared in.
ROLE_KINDS: Mapping[str, str] = MappingProxyType({
    'ustar': 'ustar',
    'ta': 'ta', 'ta_f': 'ta',
    'sw_in': 'sw_in', 'sw_in_f': 'sw_in',
    'vpd': 'vpd', 'vpd_f': 'vpd',
    'ta_f_qc': 'qc', 'sw_in_f_qc': 'qc', 'vpd_f_qc': 'qc',
})

#: Unit of the chain per kind, and the units a column can be declared in, as
#: (factor, offset): chain value = value * factor + offset.
UNITS: Mapping[str, Mapping[str, tuple[float, float]]] = MappingProxyType({
    'ustar': {'m s-1': (1.0, 0.0)},
    'ta': {'degC': (1.0, 0.0), 'K': (1.0, -273.15)},
    'sw_in': {'W m-2': (1.0, 0.0)},
    'vpd': {'kPa': (1.0, 0.0), 'hPa': (0.1, 0.0), 'Pa': (0.001, 0.0)},
    'qc': {'-': (1.0, 0.0)},
})
CHAIN_UNITS: Mapping[str, str] = MappingProxyType(
    {'ustar': 'm s-1', 'ta': 'degC', 'sw_in': 'W m-2', 'vpd': 'kPa', 'qc': '-'})

# FLUXNET/ICOS names and units (FLUXNET2015 and ONEFlux variable lists).
_FLUXNET = {
    'ustar': ('USTAR', 'm s-1'),
    'ta': ('TA', 'degC'), 'ta_f': ('TA_F', 'degC'),
    'sw_in': ('SW_IN', 'W m-2'), 'sw_in_f': ('SW_IN_F', 'W m-2'),
    'vpd': ('VPD', 'hPa'), 'vpd_f': ('VPD_F', 'hPa'),
    'ta_f_qc': ('TA_F_QC', '-'), 'sw_in_f_qc': ('SW_IN_F_QC', '-'),
    'vpd_f_qc': ('VPD_F_QC', '-'),
}

# FluxConfig fields filled from roles, per feature: (field, role).
_MDS_FIELDS = (('mds_swin', 'sw_in_f'), ('mds_ta', 'ta_f'), ('mds_vpd', 'vpd_f'))
# QC field, its role, and the driver field it belongs to.
_MDS_QC_FIELDS = (('mds_swin_qc', 'sw_in_f_qc', 'mds_swin'), ('mds_ta_qc', 'ta_f_qc', 'mds_ta'),
                  ('mds_vpd_qc', 'vpd_f_qc', 'mds_vpd'))
_BOOTSTRAP_FIELDS = (('ustar_bootstrap_ta_col', 'ta'), ('ustar_bootstrap_swin_col', 'sw_in'))
_PARTITION_FIELDS = (('partition_ta', 'ta'), ('partition_sw_in', 'sw_in'),
                     ('partition_ta_f', 'ta_f'), ('partition_sw_in_f', 'sw_in_f'),
                     ('partition_vpd_f', 'vpd_f'))
_FEATURE_ROLES = ('ta_f', 'sw_in_f', 'vpd_f')

#: Roles that fill a ``FluxConfig`` field, see :func:`config_with_roles`.
FIELD_ROLES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    **{f: (role,) for f, role in (*_MDS_FIELDS, *_BOOTSTRAP_FIELDS, *_PARTITION_FIELDS)},
    'ustar_swin_col': ('sw_in',), 'gapfilling_features': _FEATURE_ROLES})


@dataclass(frozen=True)
class RoleEntry:
    """One declared role: a column name (or a convention name matched with
    position qualifiers when ``exact`` is False) and its unit."""
    name: str
    unit: str
    exact: bool = True


@dataclass(frozen=True)
class RoleColumn:
    """One role matched to a column of the data. ``chain_column`` holds the
    values in the unit of the chain: the column itself, or the new column
    with the converted values."""
    role: str
    column: str
    unit: str
    chain_column: str


@dataclass(frozen=True)
class Roles:
    """Which column holds which quantity, and in which unit.

    Build it from a convention (:meth:`fluxnet`) or empty (``Roles()``), and
    change it with :meth:`set`. Each change returns a new ``Roles``. The roles
    are listed in ``ROLE_KINDS``: ``ustar``, ``ta``, ``sw_in`` and ``vpd``
    (measured), ``ta_f``, ``sw_in_f`` and ``vpd_f`` (gap-filled), and the QC
    flags ``ta_f_qc``, ``sw_in_f_qc`` and ``vpd_f_qc`` (0 = measured) of the
    gap-filled drivers.

    The units of the chain are m s-1 (u*), degC (TA), W m-2 (SW_IN), kPa (VPD).
    A role can be declared in another unit listed in ``UNITS`` (TA in K, VPD
    in hPa or Pa). ``init_flux_data`` then adds a column with the converted
    values. Units are taken as declared, not checked against the values.
    """
    entries: Mapping[str, RoleEntry] = field(default_factory=lambda: MappingProxyType({}))
    convention: str | None = None

    @classmethod
    def fluxnet(cls) -> Roles:
        """The FLUXNET/ICOS names and units: ``USTAR``, ``TA``, ``SW_IN``,
        ``VPD`` (hPa), ``TA_F``, ``SW_IN_F``, ``VPD_F`` (hPa) and the QC flags
        ``TA_F_QC``, ``SW_IN_F_QC``, ``VPD_F_QC``.

        Each name matches the column of this name or, if there is none, the one
        column with a position qualifier (``TA_1_1_1`` or ``TA_1``). A role
        whose name is not in the data is left out. Two qualified columns for
        one role (``TA_1_1_1`` and ``TA_1_2_1``) raise an error: choose one
        with :meth:`set`.
        """
        return cls(entries=MappingProxyType({role: RoleEntry(name, unit, exact=False)
                                             for role, (name, unit) in _FLUXNET.items()}),
                   convention='fluxnet')

    def set(self, **roles) -> Roles:
        """Return new roles with some roles set or removed.

        Args:
            **roles: Role name to column. A string keeps the unit the role has
                (from the convention, else the unit of the chain). A tuple
                ``(column, unit)`` also sets the unit. ``None`` removes the role.

        Example::

            Roles.fluxnet().set(ta_f='TA_1_1_1', vpd_f=('VPD_gf', 'hPa'), vpd=None)
        """
        entries = dict(self.entries)
        for role, value in roles.items():
            kind = _kind(role)
            if value is None:
                entries.pop(role, None)
                continue
            if isinstance(value, str):
                old = entries.get(role)
                column, unit = value, old.unit if old else CHAIN_UNITS[kind]
            elif isinstance(value, (tuple, list)) and len(value) == 2:
                column, unit = value
            else:
                raise ValueError(f"Role {role!r}: needs a column name in quotes or a column "
                                 f"and its unit, got {value!r}.")
            _check_unit(role, unit)
            entries[role] = RoleEntry(str(column), unit, exact=True)
        return dataclasses.replace(self, entries=MappingProxyType(entries))

    def resolve(self, columns: Iterable) -> tuple[RoleColumn, ...]:
        """Match the roles to ``columns``.

        Returns:
            One :class:`RoleColumn` per matched role, in the order of
            ``ROLE_KINDS``. ``chain_column`` is the column name itself when the
            unit is the unit of the chain, else ``<column>_<chain unit>``
            (``VPD_F_kPa``, ``TA_degC``).

        Raises:
            KeyError: A column set with :meth:`set` is not in ``columns``.
            ValueError: A convention name matches more than one column.
        """
        columns = [str(c) for c in columns]
        matched, missing = [], []
        for role in ROLE_KINDS:
            entry = self.entries.get(role)
            if entry is None:
                continue
            try:
                column = _match(role, entry, columns)
            except KeyError as err:
                missing.append(err.args[0])  # show all missing columns at once
                continue
            if column is None:
                continue
            kind = ROLE_KINDS[role]
            chain_column = column
            if entry.unit != CHAIN_UNITS[kind]:
                chain_column = f"{column}_{CHAIN_UNITS[kind]}"
            matched.append(RoleColumn(role, column, entry.unit, chain_column))
        if missing:
            raise KeyError('\n'.join(missing))
        return tuple(matched)

    def to_dict(self) -> dict:
        """The roles as a dict, as in the ``[roles]`` table of a site file:
        ``convention`` (if any) and each role that differs from it, as
        ``{'column': ..., 'unit': ...}``, or ``False`` for a removed role
        (TOML has no null)."""
        base = Roles.fluxnet().entries if self.convention == 'fluxnet' else {}
        out = {'convention': self.convention} if self.convention else {}
        for role in ROLE_KINDS:
            entry, ref = self.entries.get(role), base.get(role)
            if entry == ref:
                continue
            out[role] = False if entry is None else {'column': entry.name, 'unit': entry.unit}
        return out

    @classmethod
    def from_dict(cls, d: Mapping) -> Roles:
        """Roles from a dict as written by :meth:`to_dict`. A role value can
        also be a plain column name, and ``False`` (or ``None``) removes a
        role of the convention. ``convention`` is ``'fluxnet'`` or left out
        (no convention)."""
        d = dict(d)
        convention = d.pop('convention', None)
        if convention not in (None, 'fluxnet'):
            raise ValueError(f"Unknown roles convention {convention!r}. Valid: 'fluxnet'.")
        roles = cls.fluxnet() if convention == 'fluxnet' else cls()
        values = {}
        for role, value in d.items():
            if value is False:
                value = None
            elif isinstance(value, Mapping):
                unknown = set(value) - {'column', 'unit'}
                if unknown or 'column' not in value:
                    raise ValueError(f"Role {role!r}: needs {{ column = ..., unit = ... }}, "
                                     f"got keys {sorted(value)}.")
                value = (value['column'], value['unit']) if 'unit' in value else value['column']
            values[role] = value
        return roles.set(**values)


def _kind(role: str) -> str:
    if role not in ROLE_KINDS:
        raise ValueError(f"Unknown role {role!r}. {did_you_mean(role, ROLE_KINDS)}")
    return ROLE_KINDS[role]


def _check_unit(role: str, unit: str) -> None:
    valid = UNITS[_kind(role)]
    if unit not in valid:
        raise ValueError(f"Role {role!r}: unknown unit {unit!r}. {did_you_mean(str(unit), valid)}")


def _match(role: str, entry: RoleEntry, columns: list[str]) -> str | None:
    if entry.exact:
        if entry.name not in columns:
            raise KeyError(f"Role {role!r}: column {entry.name!r} is not in the data. "
                           f"{did_you_mean(entry.name, columns, columns_hint(columns))}")
        return entry.name
    if entry.name in columns:
        return entry.name
    found = qualified_matches(entry.name, columns)
    if len(found) > 1:
        raise ValueError(
            f"Role {role!r}: the convention name {entry.name!r} matches {len(found)} "
            f"columns {found}. Choose one, e.g. roles.set({role}={found[0]!r}).")
    return found[0] if found else None


def columns_hint(columns) -> str:
    """Where to find the names of the input columns, for an error message."""
    return (f"The data have {len(columns)} columns. The header of the input files gives "
            f"their names.")


def qualified_matches(name: str, columns) -> list:
    """The columns named ``name`` with a position qualifier (``TA_1_1_1``,
    ``TA_1``), in the order of ``columns``."""
    pattern = re.compile(rf"^{re.escape(name)}(_\d+_\d+_\d+|_\d+)$")
    return [c for c in map(str, columns) if pattern.match(c)]


def add_role_columns(df, matched: tuple[RoleColumn, ...]):
    """Return ``df`` with a converted column for each role whose unit is not
    the unit of the chain. ``df`` itself is not changed."""
    converted = [m for m in matched if m.chain_column != m.column]
    if not converted:
        return df
    df = df.copy()
    done = {}
    for m in converted:
        source = (m.column, m.unit)
        if done.get(m.chain_column) == source:
            continue  # another role has the same column, for example vpd and vpd_f
        if m.chain_column in df.columns:
            raise ValueError(f"Role {m.role!r}: the converted column {m.chain_column!r} "
                             f"is already in the data. Rename it, or declare the role "
                             f"on that column.")
        factor, offset = UNITS[ROLE_KINDS[m.role]][m.unit]
        df[m.chain_column] = df[m.column] * factor + offset
        done[m.chain_column] = source
    return df


def role_links(matched: tuple[RoleColumn, ...]) -> dict:
    """The converted columns of :func:`add_role_columns` as ``{column:
    [(converted column, factor, offset), ...]}``."""
    links: dict = {}
    for m in matched:
        if m.chain_column != m.column:
            factor, offset = UNITS[ROLE_KINDS[m.role]][m.unit]
            link = (m.chain_column, factor, offset)
            if link not in links.setdefault(m.column, []):
                links[m.column].append(link)
    return links


def config_with_roles(config, roles: tuple[RoleColumn, ...]):
    """Fill the empty column fields of a ``FluxConfig`` from matched roles.

    Only fields of the enabled features are filled, and only when they are
    ``None``: a field set on the config always wins. The main gap-filling
    method (``gapfill_main``) counts as enabled, as its flag.

    - MDS (``gapfill_mds`` or ``gapfill_main='mds'``): ``mds_swin``, ``mds_ta``, ``mds_vpd`` from
      ``sw_in_f``, ``ta_f``, ``vpd_f``. Their ``*_qc`` from the QC roles, but
      only where the driver column is the one of the role.
    - Random Forest, XGBoost: ``gapfilling_features`` from ``ta_f``,
      ``sw_in_f`` and ``vpd_f`` (those that are declared).
    - u* detection (``ustar_detection_mode='bootstrap'``):
      ``ustar_bootstrap_ta_col`` and ``ustar_bootstrap_swin_col`` from ``ta``
      and ``sw_in``. Constant mode with ``ustar_nighttime_only``:
      ``ustar_swin_col`` from ``sw_in``.
    - Partitioning (any variant): ``partition_ta``, ``partition_sw_in`` from
      ``ta``, ``sw_in``, and ``partition_ta_f``, ``partition_sw_in_f``,
      ``partition_vpd_f`` from the gap-filled roles. ``partition_vpd_f`` only
      while ``partition_vpd_in_kpa`` is True, because the roles give kPa.

    Returns:
        The new config and the names of the filled fields.
    """
    from diive.flux.postprocessingchain.run_chain import _partition_flags
    col = {m.role: m.chain_column for m in roles}
    mds = config.gapfill_mds or config.gapfill_main == 'mds'
    pairs = []
    if mds:
        pairs += _MDS_FIELDS
    if config.ustar_detection_mode == 'bootstrap':
        pairs += _BOOTSTRAP_FIELDS
    elif config.ustar_nighttime_only:
        pairs += [('ustar_swin_col', 'sw_in')]
    if _partition_flags(config):
        pairs += [p for p in _PARTITION_FIELDS
                  if p[0] != 'partition_vpd_f' or config.partition_vpd_in_kpa]
    filled = {f: col[role] for f, role in pairs
              if getattr(config, f) is None and role in col}
    if mds:
        driver_role = dict(_MDS_FIELDS)
        for f, role, driver in _MDS_QC_FIELDS:
            used = filled.get(driver, getattr(config, driver))
            if (getattr(config, f) is None and role in col
                    and used == col.get(driver_role[driver])):
                filled[f] = col[role]
    ml = (config.gapfill_rf or config.gapfill_xgb or config.gapfill_xgb_wetnight
          or config.gapfill_main in ('rf', 'xgb', 'xgbwn'))
    features = [col[r] for r in _FEATURE_ROLES if r in col]
    if ml and not config.gapfilling_features and features:
        filled['gapfilling_features'] = features
    return dataclasses.replace(config, **filled), list(filled)
