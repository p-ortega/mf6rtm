import numpy as np
import pytest

from mf6rtm.simulation.layout import check_no_removed_cells, read_layout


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


def memory(model, nodes, packages=None):
    """Memory of one transport model with `nodes` cells and 1-based feature entries per package."""
    packages = packages or {}
    nfeatures = sum(len(v) for v in packages.values())
    values = {
        f"{model}/DIS/NODES": [nodes],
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

    def test_removed_cells_stop_with_issue_8(self):
        mf6 = FakeMf6(memory("CL", 95))
        layout = read_layout(mf6, ["Cl"])
        with pytest.raises(ValueError, match="#8"):
            check_no_removed_cells(layout, nxyz=100)

    def test_no_removed_cells_passes(self):
        mf6 = FakeMf6(memory("CL", 5, {"LKT-1": [6]}))
        check_no_removed_cells(read_layout(mf6, ["Cl"]), nxyz=5)
