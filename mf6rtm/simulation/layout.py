"""Where grid cells and advanced-package features sit in a transport model's concentration array.

With an advanced transport package (LKT, SFT, MWT, UZT), MODFLOW 6 stores the
grid cells first in ``<model>/X`` and then one entry per lake, reach or well.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Layout:
    """Layout of ``<model>/X``, the same for every component transport model.

    Attributes
    ----------
    ncells : int
        Number of grid cells MODFLOW 6 solves (``DIS/NODES``). They are the
        first ``ncells`` entries of ``X``.
    neq : int
        Length of ``X``: the cells plus one entry per feature.
    packages : dict[str, numpy.ndarray]
        Transport package name (for example ``"LKT-1"``) to the 0-based
        entries of its features in ``X``.
    """

    ncells: int
    neq: int
    packages: dict = field(default_factory=dict)

    @property
    def cells(self) -> slice:
        """Slice of ``X`` that holds the grid cells."""
        return slice(0, self.ncells)


def _read_model_layout(mf6api, model: str) -> Layout:
    model = model.upper()
    ncells = int(mf6api.get_value(mf6api.get_var_address("NODES", model, "DIS"))[0])
    neq = int(mf6api.get_value(mf6api.get_var_address("NEQ", model))[0])
    names = set(mf6api.get_input_var_names()) | set(mf6api.get_output_var_names())
    packages = {}
    for name in sorted(names):
        parts = name.split("/")
        if len(parts) == 3 and parts[0] == model and parts[2] == "IDXLOCNODE":
            # MODFLOW 6 positions are 1-based
            packages[parts[1]] = mf6api.get_value(name).astype(int) - 1
    for name, entries in packages.items():
        if np.any(entries < ncells) or np.any(entries >= neq):
            raise ValueError(
                f"{model}/{name}: feature entries {entries + 1} are not after the "
                f"{ncells} grid cells in X (length {neq})."
            )
    return Layout(ncells, neq, packages)


def read_layout(mf6api, models: list[str]) -> Layout:
    """Read the layout of ``X`` for the component transport models.

    Parameters
    ----------
    mf6api : Mf6API
        MODFLOW 6 API instance, after ``initialize``.
    models : list of str
        Names of the transport models coupled with PhreeqcRM.

    Returns
    -------
    Layout
        The layout of the first model.

    Raises
    ------
    ValueError
        If the models do not all have the same cells and features.
    """
    layouts = [_read_model_layout(mf6api, model) for model in models]
    first = layouts[0]
    first_entries = sorted(np.concatenate([[], *first.packages.values()]).tolist())
    for model, layout in zip(models[1:], layouts[1:]):
        entries = sorted(np.concatenate([[], *layout.packages.values()]).tolist())
        if (layout.ncells, layout.neq, entries) != (first.ncells, first.neq, first_entries):
            raise ValueError(
                f"Transport model {model.upper()} has {layout.ncells} cells and "
                f"{layout.neq - layout.ncells} features, but {models[0].upper()} has "
                f"{first.ncells} cells and {first.neq - first.ncells} features. Every "
                "component model needs the same grid and the same advanced transport packages."
            )
    return first


def check_no_removed_cells(layout: Layout, nxyz: int) -> None:
    """Stop if MODFLOW 6 solves fewer cells than the grid has (cells removed by IDOMAIN).

    Raises
    ------
    ValueError
        If ``layout.ncells`` differs from ``nxyz``.
    """
    if layout.ncells != nxyz:
        raise ValueError(
            f"MODFLOW 6 solves {layout.ncells} cells but the grid has {nxyz}. "
            "Grids with cells removed by IDOMAIN are not supported yet, see issue #8: "
            "https://github.com/p-ortega/mf6rtm/issues/8"
        )
