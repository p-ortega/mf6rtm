"""Table input for mup3d keyword blocks.

Each keyword takes a ``components`` table (one row per component per block)
and an optional ``settings`` table (one row per block), both as pandas
DataFrames, plus keyword arguments for options shared by all blocks. Column
names follow the PHREEQC 3 manual. The ``block`` column holds the block
number written after the keyword (``SOLUTION 10``), and ``note`` is the
description written after it. An empty cell (NaN) means the value is not
given: the block takes the keyword argument, if any, or else the default.
For most fields the default is to leave the field out of the script, so
that PHREEQC uses its own default.

The exception is the ``equilibrate`` column of the EXCHANGE and SURFACE
settings, where an empty cell means ``"none"``, because ``pd.read_csv``
also reads ``None`` and ``NA`` as empty cells. See ``ExchangePhases`` and
``SurfacePhases`` for how ``equilibrate`` is chosen.
"""

import re
import warnings

import numpy as np
import pandas as pd

DICT_DEPRECATION = (
    "{name}: dict input is deprecated and will be removed in v1.0.0; "
    "pass a components DataFrame instead"
)

SOLUTION_COMPONENT_COLUMNS = {
    "required": ["block", "element", "conc"],
    "optional": ["units", "as", "gfw", "redox", "charge", "phase", "phase_si"],
}
# allowed columns of the settings table; pH and pe are rows of the components table
SOLUTION_SETTING_COLUMNS = [
    "block", "note", "temp", "pressure", "redox", "units", "density", "density_calculate",
]
# keyword options shared by all solutions; a solution's own value overrides them
SOLUTION_OPTIONS = [
    "temp", "pressure", "pH", "pe", "redox", "units", "density", "density_calculate",
]
EQUILIBRIUM_PHASE_COMPONENT_COLUMNS = {
    "required": ["block", "phase"],
    "optional": ["si", "m0", "alternative", "constraint", "force_equality"],
}
EQUILIBRIUM_PHASE_SETTING_COLUMNS = ["block", "note"]
EXCHANGE_COMPONENT_COLUMNS = {
    "required": ["block", "exchanger"],
    "optional": ["m0", "phase", "phase_type", "per_mole"],
}
EXCHANGE_OPTIONS = ["equilibrate", "pitzer_exchange_gammas"]
EXCHANGE_SETTING_COLUMNS = ["block", "note"] + EXCHANGE_OPTIONS
SURFACE_COMPONENT_COLUMNS = {
    "required": ["block", "surface"],
    "optional": ["sites", "area", "mass", "phase", "phase_type", "per_mole", "area_per_mole"],
}
SURFACE_OPTIONS = ["equilibrate", "sites_units", "no_edl", "diffuse_layer", "donnan",
                   "only_counter_ions"]
SURFACE_SETTING_COLUMNS = ["block", "note"] + SURFACE_OPTIONS
# KINETICS also takes parm1, parm2, ... columns (see KINETIC_PARM)
KINETIC_COMPONENT_COLUMNS = {
    "required": ["block", "rate", "m0"],
    "optional": ["formula", "tol"],
}
KINETIC_OPTIONS = ["step_divide", "runge_kutta", "bad_step_max", "cvode", "cvode_steps",
                   "cvode_order"]
# PhreeqcRM reacts each cell over the time step it is given, so KINETICS -steps has no effect
STEPS_NO_EFFECT = ("KINETICS -steps has no effect in mf6rtm: each reaction step lasts one "
                   "MODFLOW 6 time step, set in the TDIS package")
KINETIC_SETTING_COLUMNS = ["block", "note"] + KINETIC_OPTIONS

# columns whose values must be numbers
SOLUTION_NUMERIC = ("conc", "gfw", "phase_si", "temp", "pressure", "density", "pH", "pe")
# columns whose values must be True or False
SOLUTION_FLAGS = ("density_calculate",)
EQUILIBRIUM_PHASE_NUMERIC = ("si", "m0")
EXCHANGE_NUMERIC = ("m0", "per_mole")
EXCHANGE_FLAGS = ("pitzer_exchange_gammas",)
SURFACE_NUMERIC = ("sites", "area", "mass", "per_mole", "area_per_mole")
SURFACE_FLAGS = ("no_edl", "only_counter_ions")
# True/False, or the thickness of the diffuse layer in m
SURFACE_LAYERS = ("diffuse_layer", "donnan")
KINETIC_NUMERIC = ("m0", "tol")
KINETIC_SETTING_NUMERIC = ("step_divide", "runge_kutta", "bad_step_max", "cvode_steps",
                           "cvode_order")
KINETIC_FLAGS = ("cvode",)
# KINETICS options that take an integer, and the values PHREEQC allows
KINETIC_INTEGERS = ("runge_kutta", "bad_step_max", "cvode_steps", "cvode_order")
RUNGE_KUTTA_ORDERS = (1, 2, 3, 6)
CVODE_ORDERS = (1, 2, 3, 4, 5)
KINETIC_PARM = re.compile(r"parm(\d+)$")

# a line of EXCHANGE or SURFACE may be related to a phase or a kinetic reactant
PHASE_TYPES = ("equilibrium_phase", "kinetic_reactant")
SITES_UNITS = ("absolute", "density")
# the electrostatic models of SURFACE; at most one per block
SURFACE_MODELS = ("no_edl", "diffuse_layer", "donnan")

# PHREEQC defaults for EQUILIBRIUM_PHASES lines
DEFAULT_SI = 0.0
DEFAULT_M0 = 10.0
CONSTRAINTS = ("dissolve_only", "precipitate_only")

# pH and pe are component rows, so that they can carry charge or phase
_SOLUTION_SPECIAL = ("pH", "pe")


def warn_dict_input(name, stacklevel=3):
    """Warn that dict input to a keyword block is deprecated."""
    warnings.warn(DICT_DEPRECATION.format(name=name), DeprecationWarning,
                  stacklevel=stacklevel)


def is_given(value):
    """Return True unless ``value`` is None or NaN."""
    if value is None:
        return False
    try:
        return not pd.isna(value)
    except (TypeError, ValueError):
        return True


def as_flag(value, column):
    """Read a boolean cell; empty means False."""
    if not is_given(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ValueError(f"Column '{column}' must be True or False, got {value!r}")


def as_number(value, what):
    """Read a numeric cell, naming the cell in the error."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number, got {value!r}") from None


def as_block_number(value):
    """Read a block number; it must be a non-negative integer."""
    if isinstance(value, (bool, np.bool_)) or not is_given(value):
        raise ValueError(f"Block numbers must be non-negative integers, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Block numbers must be non-negative integers, got {value!r}") from None
    if not number.is_integer() or number < 0:
        raise ValueError(f"Block numbers must be non-negative integers, got {value!r}")
    return int(number)


def check_columns(df, required, optional, table):
    """Check that ``df`` is a DataFrame with known and required columns."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{table} must be a pandas DataFrame, got {type(df).__name__}")
    allowed = list(required) + list(optional)
    unknown = [col for col in df.columns if col not in allowed]
    if unknown:
        raise ValueError(f"Unknown column(s) {unknown} in {table}; allowed columns are {allowed}")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) {missing} in {table}")


def row_values(row, columns):
    """Return the given (non-NaN) cells of a row, keyed by column."""
    return {col: row[col] for col in columns if col in row.index and is_given(row[col])}


def read_settings(settings, columns, numeric, table, flags=()):
    """Read a settings table into ``{block: {column: value}}``.

    Only given cells are kept. ``note`` is stripped to a single line.
    """
    values = {}
    if settings is None:
        return values
    optional = [col for col in columns if col != "block"]
    check_columns(settings, ["block"], optional, table)
    for _, row in settings.iterrows():
        number = as_block_number(row["block"])
        if number in values:
            raise ValueError(f"Block {number} appears more than once in {table}")
        given = row_values(row, optional)
        for key in given:
            if key in numeric:
                given[key] = as_number(given[key], f"'{key}' for block {number} in {table}")
            elif key in flags:
                given[key] = as_flag(given[key], key)
        if "note" in given:
            given["note"] = " ".join(str(given["note"]).split())
        values[number] = given
    return values


def check_options(options, allowed, numeric, keyword, flags=()):
    """Check keyword-level options against the allowed settings."""
    unknown = [key for key in options if key not in allowed]
    if unknown:
        raise TypeError(f"{keyword} got unknown option(s) {unknown}; allowed options are {list(allowed)}")
    checked = {}
    for key, value in options.items():
        if key in numeric:
            value = as_number(value, f"{keyword} option '{key}'")
        elif key in flags:
            value = as_flag(value, key)
        checked[key] = value
    return checked


def check_density(block_numbers, options, block_settings):
    """Check that ``density_calculate`` comes with a ``density`` value."""
    for number in block_numbers:
        merged = {**options, **block_settings.get(number, {})}
        if merged.get("density_calculate") and "density" not in merged:
            raise ValueError(f"Solution {number}: 'density_calculate' needs a 'density' value")


def fmt(value):
    """Format a number the same way as the dict-input block writers."""
    return f"{float(value):.5e}"


def header(keyword, number, note=None):
    """Return the first line of a keyword block."""
    line = f"{keyword} {number}"
    if note:
        line += f" {note}"
    return line + "\n"


def warn_settings_only(block_settings, components, label, keyword, written_with):
    """Warn about blocks that are in the settings table but not in the components table.

    Such a block is still written, because it may be intended (PHREEQC accepts
    an empty block), but it is more often a typo in a block number.
    """
    only = sorted(set(block_settings) - set(components))
    if only:
        warnings.warn(
            f"{label}(s) {only} are in the settings table but not in the components "
            f"table; {keyword} {', '.join(map(str, only))} will be written with {written_with}",
            UserWarning, stacklevel=4,
        )


def read_solution_tables(components, settings=None):
    """Read the Solutions components and settings tables.

    Returns
    -------
    block_numbers : list of int
        Solution numbers, sorted.
    entries : dict
        ``{number: {element: {column: value}}}`` in table order.
    block_settings : dict
        ``{number: {setting: value}}``, including ``note``.
    """
    table = "Solutions components"
    check_columns(components, SOLUTION_COMPONENT_COLUMNS["required"],
                  SOLUTION_COMPONENT_COLUMNS["optional"], table)
    block_settings = read_settings(settings, SOLUTION_SETTING_COLUMNS, SOLUTION_NUMERIC,
                                   "Solutions settings", SOLUTION_FLAGS)

    entries = {}
    for _, row in components.iterrows():
        number = as_block_number(row["block"])
        element = row["element"]
        if not is_given(element):
            raise ValueError(f"Empty 'element' in {table} for block {number}")
        element = str(element).strip()
        if not is_given(row["conc"]):
            raise ValueError(f"Empty 'conc' for {element} in solution {number}")
        block = entries.setdefault(number, {})
        if element in block:
            raise ValueError(f"{element} appears more than once in solution {number}")

        # block and element identify the row; the other columns describe it
        entry = row_values(row, ["conc"] + SOLUTION_COMPONENT_COLUMNS["optional"])
        for key in entry:
            if key in SOLUTION_NUMERIC:
                entry[key] = as_number(entry[key], f"'{key}' for {element} in solution {number}")
        entry["charge"] = as_flag(row.get("charge"), "charge")
        if "as" in entry and "gfw" in entry:
            raise ValueError(f"{element} in solution {number}: give either 'as' or 'gfw', not both")
        if entry["charge"] and "phase" in entry:
            raise ValueError(f"{element} in solution {number}: give either 'charge' or 'phase', not both")
        if "phase_si" in entry and "phase" not in entry:
            raise ValueError(f"{element} in solution {number}: 'phase_si' needs 'phase'")
        if element in _SOLUTION_SPECIAL:
            extra = [col for col in ("units", "as", "gfw", "redox") if col in entry]
            if extra:
                raise ValueError(f"{element} in solution {number} cannot have {extra}")
        block[element] = entry

    for number, block in entries.items():
        charged = [element for element, entry in block.items() if entry["charge"]]
        if len(charged) > 1:
            raise ValueError(f"Solution {number} has more than one charge balance: {charged}")

    block_numbers = sorted(set(entries) | set(block_settings))
    if not block_numbers:
        raise ValueError("Solutions tables define no solutions")
    warn_settings_only(block_settings, entries, "Solution", "SOLUTION",
                       "settings only (pure water, PHREEQC defaults)")
    return block_numbers, entries, block_settings


def apply_charge_flag(number, entries, settings, species):
    """Put the ``add_charge_flag`` charge balance on one row of a solution.

    The flag goes through the same checks as the table's ``charge`` column:
    one charge balance per solution, and not on a row with ``phase``. A
    ``pH`` or ``pe`` given as a keyword option becomes a row, so that it can
    carry the flag.

    Parameters
    ----------
    number : int
        Solution number, for error messages.
    entries : dict
        ``{element: {column: value}}`` for this solution. Not modified.
    settings : dict
        Merged settings for this solution. Not modified.
    species : str
        The row that gets the charge balance, e.g. ``"pH"`` or ``"Cl"``.

    Returns
    -------
    entries, settings : dict
        Copies with the flag applied.
    applied : bool
        False if the solution has no ``species``, so nothing was changed.

    Raises
    ------
    ValueError
        If the solution would have more than one charge balance, or the
        ``species`` row has ``phase``.
    """
    entries = {element: dict(entry) for element, entry in entries.items()}
    settings = dict(settings)
    if species not in entries and species in _SOLUTION_SPECIAL and species in settings:
        entries = {species: {"conc": settings.pop(species), "charge": False}, **entries}
    if species not in entries:
        return entries, settings, False
    if "phase" in entries[species]:
        raise ValueError(f"{species} in solution {number}: add_charge_flag cannot go on a row "
                         "with 'phase'; give either 'charge' or 'phase', not both")
    entries[species]["charge"] = True
    charged = [element for element, entry in entries.items() if entry["charge"]]
    if len(charged) > 1:
        raise ValueError(f"Solution {number} has more than one charge balance: {charged} "
                         f"(add_charge_flag={species!r} and the 'charge' column)")
    return entries, settings, True


def solution_block(number, entries, settings):
    """Write a SOLUTION block from table input.

    Parameters
    ----------
    number : int
        Solution number.
    entries : dict
        ``{element: {column: value}}`` for this solution, in table order.
    settings : dict
        Settings for this solution, already merged with keyword options and
        defaults (``units``, ``temp``, ...). ``note`` is written after the
        solution number as the PHREEQC description.

    Returns
    -------
    str
        The SOLUTION block.
    """
    script = header("SOLUTION", number, settings.get("note"))
    for key in ("units", "temp", "pressure", "density", "redox"):
        if key in settings:
            value = settings[key]
            if key == "temp":
                value = str(float(value))
            elif key in ("pressure", "density"):
                value = fmt(value)
            if key == "density" and settings.get("density_calculate"):
                value += " calculate"
            script += f"    {key} {value}\n"
    for key in _SOLUTION_SPECIAL:
        if key in settings:
            script += f"    {key} {fmt(settings[key])}\n"
    for element, entry in entries.items():
        line = f"    {element} {fmt(entry['conc'])}"
        if "units" in entry:
            line += f" {entry['units']}"
        if "as" in entry:
            line += f" as {entry['as']}"
        if "gfw" in entry:
            line += f" gfw {fmt(entry['gfw'])}"
        if "redox" in entry:
            line += f" {entry['redox']}"
        if entry["charge"]:
            line += " charge"
        if "phase" in entry:
            line += f" {entry['phase']}"
            if "phase_si" in entry:
                line += f" {fmt(entry['phase_si'])}"
        script += line + "\n"
    script += "END\n"
    return script


def read_equilibrium_phase_tables(components, settings=None):
    """Read the EquilibriumPhases components and settings tables.

    Returns
    -------
    block_numbers : list of int
        EQUILIBRIUM_PHASES numbers, sorted.
    data : dict
        ``{position: {phase: {"si": .., "m0": ..}}}`` with positions
        ``0..n-1`` in the order of ``block_numbers`` (the dict-input
        structure).
    extras : dict
        ``{number: {phase: {column: value}}}`` with the given optional
        columns other than ``si`` and ``m0``.
    block_settings : dict
        ``{number: {setting: value}}``, i.e. ``note``.
    """
    table = "EquilibriumPhases components"
    check_columns(components, EQUILIBRIUM_PHASE_COMPONENT_COLUMNS["required"],
                  EQUILIBRIUM_PHASE_COMPONENT_COLUMNS["optional"], table)
    block_settings = read_settings(settings, EQUILIBRIUM_PHASE_SETTING_COLUMNS, (),
                                   "EquilibriumPhases settings")

    blocks, extras, defaulted = {}, {}, []
    for _, row in components.iterrows():
        number = as_block_number(row["block"])
        phase = row["phase"]
        if not is_given(phase):
            raise ValueError(f"Empty 'phase' in {table} for block {number}")
        phase = str(phase).strip()
        block = blocks.setdefault(number, {})
        if phase in block:
            raise ValueError(f"{phase} appears more than once in EQUILIBRIUM_PHASES {number}")

        given = row_values(row, EQUILIBRIUM_PHASE_COMPONENT_COLUMNS["optional"])
        for key in EQUILIBRIUM_PHASE_NUMERIC:
            if key in given:
                given[key] = as_number(given[key], f"'{key}' for {phase} in EQUILIBRIUM_PHASES {number}")
        for key, default in (("si", DEFAULT_SI), ("m0", DEFAULT_M0)):
            if key not in given:
                defaulted.append(f"{key} = {default} for {phase} in EQUILIBRIUM_PHASES {number}")
        block[phase] = {
            "si": given.pop("si", DEFAULT_SI),
            "m0": given.pop("m0", DEFAULT_M0),
        }
        if "constraint" in given and given["constraint"] not in CONSTRAINTS:
            raise ValueError(f"{phase} in EQUILIBRIUM_PHASES {number}: 'constraint' must be one of "
                             f"{list(CONSTRAINTS)}, got {given['constraint']!r}")
        if "force_equality" in given:
            given["force_equality"] = as_flag(given["force_equality"], "force_equality")
        if given:
            extras.setdefault(number, {})[phase] = given

    if defaulted:
        warnings.warn(
            "EquilibriumPhases: empty cells use the PHREEQC defaults: " + "; ".join(defaulted),
            UserWarning, stacklevel=3,
        )
    block_numbers = sorted(set(blocks) | set(block_settings))
    if not block_numbers:
        raise ValueError("EquilibriumPhases tables define no blocks")
    warn_settings_only(block_settings, blocks, "EquilibriumPhases block", "EQUILIBRIUM_PHASES",
                       "every phase at m0 = 0 (fill_missing_minerals)")
    data = {pos: blocks.get(number, {}) for pos, number in enumerate(block_numbers)}
    return block_numbers, data, extras, block_settings


def equilibrium_phases_block(number, phases, extras=None, note=None):
    """Write an EQUILIBRIUM_PHASES block from table input.

    Parameters
    ----------
    number : int
        Block number.
    phases : dict
        ``{phase: {"si": .., "m0": ..}}``.
    extras : dict, optional
        ``{phase: {column: value}}`` with ``alternative``, ``constraint`` and
        ``force_equality``. Phases without extras are written as
        ``phase si m0``.
    note : str, optional
        Description written after the block number.

    Returns
    -------
    str
        The EQUILIBRIUM_PHASES block.
    """
    extras = extras or {}
    script = header("EQUILIBRIUM_PHASES", number, note)
    for phase, values in phases.items():
        extra = extras.get(phase, {})
        line = f"    {phase} {fmt(values['si'])}"
        if "alternative" in extra:
            line += f" {extra['alternative']}"
        line += f" {fmt(values['m0'])}"
        if "constraint" in extra:
            line += f" {extra['constraint']}"
        script += line + "\n"
        if "force_equality" in extra:
            script += f"        -force_equality {str(extra['force_equality']).lower()}\n"
    script += "END\n"
    return script


# ==================== equilibrate (EXCHANGE, SURFACE) ====================

def as_equilibrate(value, what):
    """Read an ``equilibrate`` value: a solution number or ``"none"``."""
    if isinstance(value, str) and value.strip().lower() == "none":
        return "none"
    try:
        return as_block_number(value)
    except ValueError:
        raise ValueError(f"{what} must be a solution number or 'none', got {value!r}") from None


def read_equilibrate(options, block_settings, keyword):
    """Check the ``equilibrate`` keyword option and settings column in place."""
    if "equilibrate" in options:
        options["equilibrate"] = as_equilibrate(options["equilibrate"],
                                                f"{keyword} option 'equilibrate'")
    for number, values in block_settings.items():
        if "equilibrate" in values:
            values["equilibrate"] = as_equilibrate(
                values["equilibrate"], f"'equilibrate' for block {number} in {keyword} settings")


def fill_empty_equilibrate(settings, block_settings):
    """Read an empty ``equilibrate`` cell in a settings table as ``"none"``.

    ``pd.read_csv`` reads ``None``, ``NA``, ``null`` and ``NaN`` as empty
    cells, and a user who writes them means no ``-equilibrate``. Blocks that
    are not in the settings table keep the option or the default.
    """
    if settings is None or "equilibrate" not in settings.columns:
        return
    for values in block_settings.values():
        values.setdefault("equilibrate", "none")


def default_equilibrate(solution_numbers):
    """Return the first solution: the lowest solution number, or 1 for dict solutions."""
    return 1 if solution_numbers is None else solution_numbers[0]


def warn_default_equilibrate(keyword, defaulted, source, change):
    """Warn which solution the blocks without an ``equilibrate`` value equilibrate with.

    ``defaulted`` is ``{solution: [block numbers]}``; ``source`` says where
    the solution comes from and ``change`` how to set it.
    """
    for solution, numbers in defaulted.items():
        blocks = f"{keyword} {', '.join(map(str, numbers))}"
        if solution is None:
            what = f"{blocks} {'is' if len(numbers) == 1 else 'are'} not equilibrated"
        else:
            verb = "equilibrates" if len(numbers) == 1 else "equilibrate"
            what = f"{blocks} {verb} with solution {solution}"
        warnings.warn(f"{what} ({source}); {change}", UserWarning, stacklevel=3)


def resolve_equilibrate(settings, solution_numbers, keyword, number):
    """Return the solution number a block equilibrates with, or None.

    ``settings`` is the block's settings merged with the keyword options.
    Without a value the block equilibrates with the first solution (the
    lowest solution number, or 1 for dict solutions); ``"none"`` writes no
    ``-equilibrate``.
    """
    value = settings.get("equilibrate")
    if value == "none":
        return None
    if value is None:
        return default_equilibrate(solution_numbers)
    if solution_numbers is not None and value not in solution_numbers:
        raise ValueError(f"{keyword} {number} equilibrates with undefined solution {value}; "
                         f"defined solutions are {solution_numbers}")
    return value


def read_related(given, name, keyword, number, amount):
    """Check a line that is either given directly or related to a phase.

    ``amount`` lists the columns of a direct line, the first one required.
    A related line has ``phase``, ``phase_type`` and ``per_mole``.
    """
    related_columns = ("phase", "phase_type", "per_mole")
    related = [col for col in related_columns if col in given]
    direct = [col for col in amount if col in given]
    where = f"{name} in {keyword} {number}"
    if related and direct:
        raise ValueError(f"{where}: give either {direct} or 'phase', 'phase_type' and "
                         "'per_mole', not both")
    if related:
        missing = [col for col in related_columns if col not in given]
        if missing:
            raise ValueError(f"{where}: a line related to a phase needs {missing}")
        if given["phase_type"] not in PHASE_TYPES:
            raise ValueError(f"{where}: 'phase_type' must be one of {list(PHASE_TYPES)}, "
                             f"got {given['phase_type']!r}")
        given["phase"] = str(given["phase"]).strip()
    elif amount[0] not in given:
        raise ValueError(f"{where}: give '{amount[0]}', or 'phase', 'phase_type' and 'per_mole'")


def read_rows(components, name_column, columns, numeric, keyword, table):
    """Read a components table into ``{block: {name: {column: value}}}``."""
    check_columns(components, columns["required"], columns["optional"], table)
    blocks = {}
    for _, row in components.iterrows():
        number = as_block_number(row["block"])
        name = row[name_column]
        if not is_given(name):
            raise ValueError(f"Empty '{name_column}' in {table} for block {number}")
        name = str(name).strip()
        block = blocks.setdefault(number, {})
        if name in block:
            raise ValueError(f"{name} appears more than once in {keyword} {number}")
        given = row_values(row, columns["optional"] + [col for col in columns["required"]
                                                       if col not in ("block", name_column)])
        for key in numeric:
            if key in given:
                given[key] = as_number(given[key], f"'{key}' for {name} in {keyword} {number}")
        block[name] = given
    return blocks


def finish_blocks(blocks, block_settings, label, keyword, written_with):
    """Return the sorted block numbers, checking that there are some."""
    block_numbers = sorted(set(blocks) | set(block_settings))
    if not block_numbers:
        raise ValueError(f"{label} tables define no blocks")
    warn_settings_only(block_settings, blocks, f"{label} block", keyword, written_with)
    return block_numbers


# ==================== EXCHANGE ====================

def read_exchange_tables(components, settings=None):
    """Read the ExchangePhases components and settings tables.

    Returns
    -------
    block_numbers : list of int
        Sorted block numbers.
    entries : dict
        ``{number: {exchanger: {column: value}}}`` in table order.
    block_settings : dict
        ``{number: {setting: value}}``.
    """
    entries = read_rows(components, "exchanger", EXCHANGE_COMPONENT_COLUMNS, EXCHANGE_NUMERIC,
                        "EXCHANGE", "ExchangePhases components")
    for number, block in entries.items():
        for name, given in block.items():
            read_related(given, name, "EXCHANGE", number, ("m0",))
    block_settings = read_settings(settings, EXCHANGE_SETTING_COLUMNS, (),
                                   "ExchangePhases settings", EXCHANGE_FLAGS)
    fill_empty_equilibrate(settings, block_settings)
    read_equilibrate({}, block_settings, "ExchangePhases")
    block_numbers = finish_blocks(entries, block_settings, "ExchangePhases", "EXCHANGE",
                                  "no exchangers")
    return block_numbers, entries, block_settings


# the block a line related to a phase takes the phase from, by phase_type
RELATED_KEYWORDS = {"equilibrium_phase": "EQUILIBRIUM_PHASES", "kinetic_reactant": "KINETICS"}


def related_lines(entries):
    """Return ``(name, phase, phase_type)`` for each line related to a phase."""
    return [(name, entry["phase"], entry["phase_type"]) for name, entry in entries.items()
            if "phase" in entry]


def check_related_blocks(entries, keyword, number, defined):
    """Check that each line related to a phase finds it in the block with the same number.

    PHREEQC takes the phase of ``X Calcite equilibrium_phase 0.5`` in
    ``EXCHANGE 3`` from ``EQUILIBRIUM_PHASES 3`` (``KINETICS 3`` for a
    kinetic reactant). ``defined`` is ``{phase_type: {block: phases}}``.
    """
    for name, phase, phase_type in related_lines(entries):
        target = f"{RELATED_KEYWORDS[phase_type]} {number}"
        phases = defined.get(phase_type, {}).get(number)
        if phases is None:
            raise ValueError(f"{name} in {keyword} {number} is related to {phase}, but {target} is "
                             f"not defined; PHREEQC takes the phase from the block with the same "
                             "number")
        if phase not in phases:
            raise ValueError(f"{name} in {keyword} {number} is related to {phase}, which is not "
                             f"in {target}")


def check_exchange_sites(entries, master_species, number):
    """Raise if a block without ``-equilibrate`` lists a bare exchange site.

    An exchange master species such as ``X`` has no cations, so PHREEQC
    cannot start from it unless it is equilibrated with a solution.
    """
    sites = [name for name in entries if name in master_species]
    if sites:
        raise ValueError(f"EXCHANGE {number} has equilibrate 'none' but lists the exchange "
                         f"site(s) {sites}, which have no composition: give 'equilibrate', or "
                         "write the exchanger with its cations, e.g. NaX or CaX2")


def exchange_block(number, entries, settings, equilibrate):
    """Write an EXCHANGE block from table input.

    Parameters
    ----------
    number : int
        Block number.
    entries : dict
        ``{exchanger: {column: value}}`` for this block.
    settings : dict
        Settings for this block merged with the keyword options.
    equilibrate : int or None
        Solution number for ``-equilibrate``, or None to leave it out.

    Returns
    -------
    str
        The EXCHANGE block.
    """
    script = header("EXCHANGE", number, settings.get("note"))
    if equilibrate is not None:
        script += f"    -equilibrate {equilibrate}\n"
    if "pitzer_exchange_gammas" in settings:
        script += f"    -pitzer_exchange_gammas {str(settings['pitzer_exchange_gammas']).lower()}\n"
    for name, entry in entries.items():
        if "phase" in entry:
            script += (f"    {name} {entry['phase']} {entry['phase_type']} "
                       f"{fmt(entry['per_mole'])}\n")
        else:
            script += f"    {name} {fmt(entry['m0'])}\n"
    script += "END\n"
    return script


# ==================== SURFACE ====================

def read_layers(settings, where):
    """Read ``diffuse_layer`` and ``donnan`` in place: True/False or a thickness in m."""
    for key in SURFACE_LAYERS:
        if key not in settings:
            continue
        value = settings[key]
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            settings[key] = value.strip().lower() == "true"
            continue
        if isinstance(value, (bool, np.bool_)) or value in (0, 1):
            settings[key] = bool(value)
            continue
        try:
            thickness = float(value)
        except (TypeError, ValueError):
            thickness = None
        if thickness is None or thickness <= 0:
            shown = value.item() if isinstance(value, np.generic) else value
            raise ValueError(f"'{key}' {where} must be True, False or a thickness in m, "
                             f"got {shown!r}")
        settings[key] = thickness


def surface_name(site):
    """Return the surface a binding site belongs to: ``Hfo`` for ``Hfo_w``."""
    return site.split("_", 1)[0]


def check_surface_area(entries, settings, number):
    """Check that the first site of each surface gives its area when PHREEQC needs it.

    PHREEQC needs the specific area for the electrostatic models, i.e.
    without ``no_edl``, and to convert sites given as a density. Only the
    first binding site of a surface gives it.
    """
    if settings.get("no_edl") and settings.get("sites_units") != "density":
        return
    seen = set()
    for site, entry in entries.items():
        surface = surface_name(site)
        if surface in seen:
            continue
        seen.add(surface)
        has_area = "area_per_mole" in entry if "phase" in entry else "area" in entry
        if not has_area:
            need = "'area_per_mole'" if "phase" in entry else "'area' and 'mass'"
            why = ("sites_units = density" if settings.get("sites_units") == "density"
                   else "the electrostatic model (set no_edl = True to leave it out)")
            raise ValueError(f"{site} in SURFACE {number}: the first site of surface {surface} "
                             f"needs {need} for {why}")


def check_surface_settings(settings, number):
    """Check the SURFACE settings of one block, merged with the keyword options."""
    where = f"SURFACE {number}"
    if "sites_units" in settings and settings["sites_units"] not in SITES_UNITS:
        raise ValueError(f"{where}: 'sites_units' must be one of {list(SITES_UNITS)}, "
                         f"got {settings['sites_units']!r}")
    models = [key for key in SURFACE_MODELS if settings.get(key)]
    if len(models) > 1:
        raise ValueError(f"{where}: give only one of {list(SURFACE_MODELS)}, got {models}")
    if settings.get("only_counter_ions") and not (settings.get("diffuse_layer")
                                                  or settings.get("donnan")):
        raise ValueError(f"{where}: 'only_counter_ions' needs 'diffuse_layer' or 'donnan'")


def read_surface_tables(components, settings=None):
    """Read the SurfacePhases components and settings tables.

    Returns
    -------
    block_numbers : list of int
        Sorted block numbers.
    entries : dict
        ``{number: {surface: {column: value}}}`` in table order.
    block_settings : dict
        ``{number: {setting: value}}``.
    """
    entries = read_rows(components, "surface", SURFACE_COMPONENT_COLUMNS, SURFACE_NUMERIC,
                        "SURFACE", "SurfacePhases components")
    for number, block in entries.items():
        for name, given in block.items():
            read_related(given, name, "SURFACE", number, ("sites", "area", "mass"))
            where = f"{name} in SURFACE {number}"
            if "phase" not in given and ("area" in given) != ("mass" in given):
                raise ValueError(f"{where}: give 'area' and 'mass' together")
            if "area_per_mole" in given and "phase" not in given:
                raise ValueError(f"{where}: 'area_per_mole' needs 'phase'")
    block_settings = read_settings(settings, SURFACE_SETTING_COLUMNS, (),
                                   "SurfacePhases settings", SURFACE_FLAGS)
    fill_empty_equilibrate(settings, block_settings)
    read_equilibrate({}, block_settings, "SurfacePhases")
    for number, values in block_settings.items():
        read_layers(values, f"for block {number} in SurfacePhases settings")
    block_numbers = finish_blocks(entries, block_settings, "SurfacePhases", "SURFACE",
                                  "no surfaces")
    return block_numbers, entries, block_settings


def surface_block(number, entries, settings, equilibrate):
    """Write a SURFACE block from table input.

    Parameters
    ----------
    number : int
        Block number.
    entries : dict
        ``{surface: {column: value}}`` for this block.
    settings : dict
        Settings for this block merged with the keyword options.
    equilibrate : int or None
        Solution number for ``-equilibrate``, or None to leave it out.

    Returns
    -------
    str
        The SURFACE block.
    """
    script = header("SURFACE", number, settings.get("note"))
    if equilibrate is not None:
        script += f"    -equilibrate {equilibrate}\n"
    if "sites_units" in settings:
        script += f"    -sites_units {settings['sites_units']}\n"
    for key in ("no_edl", "diffuse_layer", "donnan", "only_counter_ions"):
        value = settings.get(key)
        if value is True:
            script += f"    -{key}\n"
        elif value:
            script += f"    -{key} {fmt(value)}\n"
    for name, entry in entries.items():
        if "phase" in entry:
            line = f"    {name} {entry['phase']} {entry['phase_type']} {fmt(entry['per_mole'])}"
            if "area_per_mole" in entry:
                line += f" {fmt(entry['area_per_mole'])}"
        else:
            line = f"    {name} {fmt(entry['sites'])}"
            if "area" in entry:
                line += f" {fmt(entry['area'])} {fmt(entry['mass'])}"
        script += line + "\n"
    script += "END\n"
    return script


# ==================== KINETICS ====================

def parm_columns(components):
    """Return the ``parmN`` columns of a KINETICS table, checking they are parm1..parmN."""
    numbers = sorted(int(match.group(1)) for col in components.columns
                     if (match := KINETIC_PARM.match(str(col))))
    if numbers != list(range(1, len(numbers) + 1)):
        raise ValueError("KineticPhases parm columns must be parm1, parm2, ... without gaps, "
                         f"got {['parm' + str(n) for n in numbers]}")
    return [f"parm{n}" for n in numbers]


def read_kinetic_tables(components, settings=None):
    """Read the KineticPhases components and settings tables.

    Returns
    -------
    block_numbers : list of int
        Sorted block numbers.
    data : dict
        ``{position: {rate: {"m0": .., "parms": [..], "formula": .., "tol": ..}}}``
        with positions ``0..n-1`` in the order of ``block_numbers``, the
        dict-input layout. ``parms``, ``formula`` and ``tol`` are present
        only when given. Every rate is in every block (see
        ``pad_kinetic_rates``).
    block_settings : dict
        ``{number: {setting: value}}``.
    """
    if not isinstance(components, pd.DataFrame):
        raise TypeError("KineticPhases components must be a pandas DataFrame, "
                        f"got {type(components).__name__}")
    parms = parm_columns(components)
    columns = {"required": KINETIC_COMPONENT_COLUMNS["required"],
               "optional": KINETIC_COMPONENT_COLUMNS["optional"] + parms}
    blocks = read_rows(components, "rate", columns, KINETIC_NUMERIC + tuple(parms),
                       "KINETICS", "KineticPhases components")
    for number, block in blocks.items():
        for rate, given in block.items():
            if "m0" not in given:
                raise ValueError(f"Empty 'm0' for {rate} in KINETICS {number}")
            values = [given.pop(col) if col in given else None for col in parms]
            while values and values[-1] is None:
                values.pop()
            if None in values:
                raise ValueError(f"{rate} in KINETICS {number}: parm columns must be filled "
                                 "from parm1 on, without gaps")
            if values:
                given["parms"] = values
            if "formula" in given:
                given["formula"] = " ".join(str(given["formula"]).split())
    block_settings = read_settings(settings, KINETIC_SETTING_COLUMNS, KINETIC_SETTING_NUMERIC,
                                   "KineticPhases settings", KINETIC_FLAGS)
    for number, values in block_settings.items():
        check_kinetic_settings(values, f"KINETICS {number}")
    block_numbers = finish_blocks(blocks, block_settings, "KineticPhases", "KINETICS",
                                  "every rate at m0 = 0")
    data = {pos: {rate: dict(given) for rate, given in blocks.get(number, {}).items()}
            for pos, number in enumerate(block_numbers)}
    return block_numbers, pad_kinetic_rates(data), block_settings


def pad_kinetic_rates(data):
    """Add every rate to every block, as the dict input does.

    A rate missing from a block is added with ``m0`` 0 and the ``parms``,
    ``formula`` and ``tol`` of the first block that lists it, so that the
    written KINETICS lines stay valid; ``utils.fill_missing_minerals`` would
    set them to 0.
    """
    first = {}
    for block in data.values():
        for rate, values in block.items():
            first.setdefault(rate, values)
    for block in data.values():
        for rate, values in first.items():
            if rate not in block:
                block[rate] = {**values, "m0": 0.0}
    return data


def check_kinetic_settings(settings, where):
    """Check the KINETICS options of one block (or the keyword options) in place.

    Integer options are converted to int.
    """
    for key in KINETIC_INTEGERS:
        if key in settings:
            value = settings[key]
            if not float(value).is_integer() or value < 1:
                raise ValueError(f"{where}: '{key}' must be a positive integer, got {value!r}")
            settings[key] = int(value)
    if "runge_kutta" in settings and settings["runge_kutta"] not in RUNGE_KUTTA_ORDERS:
        raise ValueError(f"{where}: 'runge_kutta' must be one of {list(RUNGE_KUTTA_ORDERS)}, "
                         f"got {settings['runge_kutta']}")
    if "cvode_order" in settings and settings["cvode_order"] not in CVODE_ORDERS:
        raise ValueError(f"{where}: 'cvode_order' must be one of {list(CVODE_ORDERS)}, "
                         f"got {settings['cvode_order']}")
    if "step_divide" in settings and settings["step_divide"] <= 0:
        raise ValueError(f"{where}: 'step_divide' must be positive, got {settings['step_divide']}")


def reject_steps(options, settings):
    """Raise if ``steps`` is given as a KineticPhases option or settings column."""
    if "steps" in options or (settings is not None and "steps" in settings.columns):
        raise ValueError(f"'steps' is not supported: {STEPS_NO_EFFECT}")


def warn_dict_steps(data):
    """Warn about ``steps`` in KineticPhases dict input, which is written but has no effect."""
    given = sorted({rate for block in data.values() for rate, fields in block.items()
                    if "steps" in fields})
    if given:
        warnings.warn(f"'steps' given for {given}: {STEPS_NO_EFFECT}", UserWarning, stacklevel=3)


def check_cvode(settings, number):
    """Check that the CVODE options of a block come with ``cvode``."""
    extra = [key for key in ("cvode_steps", "cvode_order") if key in settings]
    if extra and not settings.get("cvode"):
        raise ValueError(f"KINETICS {number}: {extra} need 'cvode' = True")


def kinetics_block(number, rates, settings):
    """Write a KINETICS block from table input.

    Parameters
    ----------
    number : int
        Block number.
    rates : dict
        ``{rate: {"m0": .., "parms": [..], "formula": .., "tol": ..}}``.
    settings : dict
        Settings for this block merged with the keyword options.

    Returns
    -------
    str
        The KINETICS block.
    """
    script = header("KINETICS", number, settings.get("note"))
    for rate, values in rates.items():
        script += f"    {rate}\n"
        script += f"        -m0 {fmt(values['m0'])}\n"
        if "parms" in values:
            script += "        -parms " + " ".join(fmt(v) for v in values["parms"]) + "\n"
        if "formula" in values:
            script += f"        -formula {values['formula']}\n"
        if "tol" in values:
            script += f"        -tol {fmt(values['tol'])}\n"
    if "step_divide" in settings:
        script += f"    -step_divide {settings['step_divide']}\n"
    for key in ("runge_kutta", "bad_step_max"):
        if key in settings:
            script += f"    -{key} {settings[key]}\n"
    if "cvode" in settings:
        script += f"    -cvode {str(settings['cvode']).lower()}\n"
    for key in ("cvode_steps", "cvode_order"):
        if key in settings:
            script += f"    -{key} {settings[key]}\n"
    script += "END\n"
    return script
