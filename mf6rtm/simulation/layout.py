"""Where grid cells and advanced-package features sit in a transport model's concentration array.

With an advanced transport package (LKT, SFT, MWT, UZT), MODFLOW 6 stores the
grid cells first in ``<model>/X`` and then one entry per lake, reach or well.
Cells removed by IDOMAIN (0 or below) are not in ``X``; ``DIS/NODEUSER`` gives
the grid position of each cell that is.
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
    nxyz : int
        Number of cells in the full grid, removed cells included
        (``DIS/NODESUSER``). Defaults to ``ncells``.
    nodeuser : numpy.ndarray
        0-based grid position of each solved cell, in ``X`` order. Defaults
        to ``0 .. ncells - 1``.
    """

    ncells: int
    neq: int
    packages: dict = field(default_factory=dict)
    nxyz: int | None = None
    nodeuser: np.ndarray | None = None

    def __post_init__(self):
        # frozen dataclass: fill the defaults through object.__setattr__
        if self.nxyz is None:
            object.__setattr__(self, "nxyz", self.ncells)
        if self.nodeuser is None:
            object.__setattr__(self, "nodeuser", np.arange(self.ncells))

    @property
    def cells(self) -> slice:
        """Slice of ``X`` that holds the grid cells."""
        return slice(0, self.ncells)

    @property
    def has_removed_cells(self) -> bool:
        """True if the grid has cells that MODFLOW 6 does not solve."""
        return self.ncells < self.nxyz

    def spread(self, cell_values: np.ndarray, grid_values: np.ndarray) -> np.ndarray:
        """Put solved-cell values (last axis ``ncells``) at their places in a copy of ``grid_values``."""
        grid = np.array(grid_values, dtype=float, copy=True)
        grid[..., self.nodeuser] = cell_values
        return grid

    def pick(self, grid_values: np.ndarray) -> np.ndarray:
        """Take the solved cells, in ``X`` order, out of a full-grid array (last axis ``nxyz``)."""
        return np.asarray(grid_values)[..., self.nodeuser]


def _read_model_layout(mf6api, model: str) -> Layout:
    model = model.upper()
    ncells = int(mf6api.get_value(mf6api.get_var_address("NODES", model, "DIS"))[0])
    neq = int(mf6api.get_value(mf6api.get_var_address("NEQ", model))[0])
    nxyz = int(mf6api.get_value(mf6api.get_var_address("NODESUSER", model, "DIS"))[0])
    if ncells < nxyz:
        # MODFLOW 6 positions are 1-based
        nodeuser = mf6api.get_value(mf6api.get_var_address("NODEUSER", model, "DIS")).astype(int) - 1
    else:
        # with no removed cells NODEUSER is a one-entry placeholder
        nodeuser = np.arange(ncells)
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
    return Layout(ncells, neq, packages, nxyz, nodeuser)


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
        if layout.nxyz != first.nxyz or not np.array_equal(layout.nodeuser, first.nodeuser):
            raise ValueError(
                f"Transport model {model.upper()} has different cells removed by IDOMAIN "
                f"than {models[0].upper()}. Every component model needs the same IDOMAIN."
            )
    return first


def check_grid_size(layout: Layout, nxyz: int) -> None:
    """Stop if MODFLOW 6's full grid size differs from the grid size mf6rtm uses.

    Raises
    ------
    ValueError
        If ``layout.nxyz`` differs from ``nxyz``.
    """
    if layout.nxyz != nxyz:
        raise ValueError(
            f"The transport models have {layout.nxyz} grid cells but the grid has {nxyz}."
        )
