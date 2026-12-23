import numpy as np
import pytest

from mf6rtm.simulation.layout import Layout, read_layout


class FakeMf6:
    """Stand-in for the MODFLOW 6 API: a dict of memory addresses to arrays."""

    def __init__(self, values):
        self.values = {k: np.asarray(v) for k, v in values.items()}

    def get_var_address(self, var_name, component_name, subcomponent_name=""):
        parts = [component_name, subcomponent_name, var_name]
        return "/".join(p for p in parts if p).upper()

    def get_input_var_names(self):
        return list(self.values)

    def get_output_var_names(self):
        return []

    def get_value(self, address):
        return self.values[address].copy()

    def set_value(self, address, values):
        if len(values) != len(self.values[address]):
            raise ValueError(f"{address}: sent {len(values)} values, memory holds {len(self.values[address])}")
        self.values[address] = np.array(values, copy=True)


def memory(model, nodes, packages=None, nodeuser=None, nodesuser=None):
    """Memory of one transport model with `nodes` cells and 1-based feature entries per package.

    `nodeuser` is MODFLOW 6's 1-based grid number of each solved cell; without it no cell is removed.
    """
    packages = packages or {}
    nfeatures = sum(len(v) for v in packages.values())
    values = {
        f"{model}/DIS/NODES": [nodes],
        # with no removed cells MODFLOW 6 keeps a one-entry placeholder [0]
        f"{model}/DIS/NODESUSER": [nodesuser if nodesuser is not None else nodes],
        f"{model}/DIS/NODEUSER": np.array(nodeuser if nodeuser is not None else [0], dtype=np.int32),
        f"{model}/NEQ": [nodes + nfeatures],
        f"{model}/X": np.zeros(nodes + nfeatures),
    }
    for name, entries in packages.items():
        values[f"{model}/{name}/IDXLOCNODE"] = np.array(entries, dtype=np.int32)
    return values


class TestReadLayout:

    def test_one_lake(self):
        mf6 = FakeMf6(memory("CL", 5, {"LKT-1": [6]}))
        layout = read_layout(mf6, ["Cl"])
        assert layout.ncells == 5
        assert layout.neq == 6
        assert list(layout.packages) == ["LKT-1"]
        np.testing.assert_array_equal(layout.packages["LKT-1"], [5])

    def test_lake_stream_and_well(self):
        mf6 = FakeMf6(memory("CL", 5, {"LKT-1": [6], "SFT-1": [7, 8], "MWT-1": [9]}))
        layout = read_layout(mf6, ["Cl"])
        assert layout.ncells == 5
        assert layout.neq == 9
        np.testing.assert_array_equal(layout.packages["LKT-1"], [5])
        np.testing.assert_array_equal(layout.packages["SFT-1"], [6, 7])
        np.testing.assert_array_equal(layout.packages["MWT-1"], [8])

    def test_no_advanced_packages(self):
        mf6 = FakeMf6(memory("CL", 5))
        layout = read_layout(mf6, ["Cl"])
        assert layout.ncells == 5
        assert layout.neq == 5
        assert layout.packages == {}

    def test_component_models_that_disagree(self):
        values = memory("CL", 5, {"LKT-1": [6]})
        values.update(memory("NA", 5))
        mf6 = FakeMf6(values)
        with pytest.raises(ValueError, match="NA"):
            read_layout(mf6, ["Cl", "Na"])

    def test_component_models_that_agree(self):
        values = memory("CL", 5, {"LKT-1": [6]})
        values.update(memory("NA", 5, {"LKT-1": [6]}))
        layout = read_layout(FakeMf6(values), ["Cl", "Na"])
        np.testing.assert_array_equal(layout.packages["LKT-1"], [5])

    def test_flow_model_packages_are_ignored(self):
        values = memory("CL", 5, {"LKT-1": [6]})
        values["GWF/LAK-1/IDXLOCNODE"] = np.array([], dtype=np.int32)
        values["GWF/MAW-1/IDXLOCNODE"] = np.array([6], dtype=np.int32)
        layout = read_layout(FakeMf6(values), ["Cl"])
        assert list(layout.packages) == ["LKT-1"]


class TestRemovedCells:
    """Cells removed by IDOMAIN (0 or below) are left out of X; NODEUSER maps solved cells to the grid."""

    # 3 x 1 x 4 grid, grid cells 2 and 7 (1-based) removed, as MODFLOW 6 reports it
    NODEUSER = [1, 3, 4, 5, 6, 8, 9, 10, 11, 12]

    def test_removed_cells(self):
        mf6 = FakeMf6(memory("CL", 10, nodeuser=self.NODEUSER, nodesuser=12))
        layout = read_layout(mf6, ["Cl"])
        assert layout.ncells == 10
        assert layout.nxyz == 12
        np.testing.assert_array_equal(layout.nodeuser, [0, 2, 3, 4, 5, 7, 8, 9, 10, 11])

    def test_no_removed_cells(self):
        layout = read_layout(FakeMf6(memory("CL", 5)), ["Cl"])
        assert layout.nxyz == 5
        np.testing.assert_array_equal(layout.nodeuser, np.arange(5))

    def test_removed_cells_and_lake(self):
        mf6 = FakeMf6(memory("CL", 10, {"LKT-1": [11]}, nodeuser=self.NODEUSER, nodesuser=12))
        layout = read_layout(mf6, ["Cl"])
        assert layout.neq == 11
        np.testing.assert_array_equal(layout.packages["LKT-1"], [10])
        np.testing.assert_array_equal(layout.nodeuser, [0, 2, 3, 4, 5, 7, 8, 9, 10, 11])

    def test_component_models_with_different_removed_cells(self):
        values = memory("CL", 10, nodeuser=self.NODEUSER, nodesuser=12)
        values.update(memory("NA", 10, nodeuser=[1, 2, 3, 4, 5, 6, 8, 9, 10, 11], nodesuser=12))
        with pytest.raises(ValueError, match="NA"):
            read_layout(FakeMf6(values), ["Cl", "Na"])

    def test_spread_and_pick(self):
        layout = Layout(ncells=3, neq=3, nxyz=5, nodeuser=np.array([0, 2, 4]))
        grid = layout.spread(np.array([[1.0, 2.0, 3.0]]), np.full((1, 5), 9.0))
        np.testing.assert_array_equal(grid, [[1.0, 9.0, 2.0, 9.0, 3.0]])
        np.testing.assert_array_equal(layout.pick(grid[0]), [1.0, 2.0, 3.0])

    def test_layout_defaults_to_no_removed_cells(self):
        layout = Layout(ncells=4, neq=6)
        assert layout.nxyz == 4
        np.testing.assert_array_equal(layout.nodeuser, np.arange(4))
