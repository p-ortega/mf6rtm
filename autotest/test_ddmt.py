import warnings

import numpy as np
import pytest
from unittest.mock import MagicMock

from mf6rtm.config import MF6RTMConfig
from mf6rtm.simulation.ddmt import ImmobileChemistry


def _make_mock_mf6rtm(nxyz=4, components=("Cl", "Charge"), input_vars=None, values=None):
    """Minimal mock Mf6RTM with an MF6 API that holds named arrays (no model run)."""
    mock = MagicMock()
    mock.wd = "."
    mock.nxyz = nxyz
    mock.charge_offset = 0.0
    mock.min_concentration = None
    mock.no_react_idx = None
    mock.component_model_dict = {c: f"gwt_{c.lower()}" for c in components}
    mock.phreeqcbmi.components = list(components)
    memory = dict(values or {})
    mock.mf6api.get_input_var_names.return_value = input_vars if input_vars is not None else [f"GWT_{c.upper()}/IST_0/CIMNEW" for c in components]
    mock.mf6api.get_value.side_effect = lambda address: np.array(memory[address], dtype=float)
    mock.mf6api.set_value.side_effect = lambda address, value: memory.__setitem__(address, np.array(value))
    mock.memory = memory
    return mock


def _make_immobile(mock, theta_im=(0.1, 0.0, 0.1, 0.1)):
    """ImmobileChemistry with addresses, theta_im and a mock immobile PhreeqcRM already set."""
    immobile = ImmobileChemistry(mock, "immobile/mf6rtm.yaml")
    immobile.addresses = {c: f"GWT_{c.upper()}/IST_0" for c in mock.phreeqcbmi.components}
    immobile.theta_im = np.array(theta_im)
    immobile.phreeqcbmi = MagicMock()
    immobile.phreeqcbmi.components = list(mock.phreeqcbmi.components)
    immobile.phreeqcbmi.ncomps = len(mock.phreeqcbmi.components)
    immobile.mask = immobile._reaction_mask()
    return immobile


class TestFindIstAddresses:
    """Test suite for locating the IST package of each transport model."""

    def test_one_ist_per_model(self):
        mock = _make_mock_mf6rtm()
        immobile = ImmobileChemistry(mock, "immobile.yaml")
        addresses = immobile._find_ist_addresses()
        assert addresses == {"Cl": "GWT_CL/IST_0", "Charge": "GWT_CHARGE/IST_0"}

    def test_user_package_name(self):
        input_vars = ["GWT_CL/MYIST/CIMNEW", "GWT_CHARGE/MYIST/CIMNEW", "GWT_CL/MST/POROSITY"]
        mock = _make_mock_mf6rtm(input_vars=input_vars)
        addresses = ImmobileChemistry(mock, "immobile.yaml")._find_ist_addresses()
        assert addresses["Cl"] == "GWT_CL/MYIST"

    def test_missing_ist_raises(self):
        mock = _make_mock_mf6rtm(input_vars=["GWT_CL/IST_0/CIMNEW"])
        immobile = ImmobileChemistry(mock, "immobile.yaml")
        with pytest.raises(ValueError, match="gwt_charge"):
            immobile._find_ist_addresses()

    def test_two_ist_packages_raise(self):
        input_vars = ["GWT_CL/IST_0/CIMNEW", "GWT_CL/IST_1/CIMNEW", "GWT_CHARGE/IST_0/CIMNEW"]
        mock = _make_mock_mf6rtm(input_vars=input_vars)
        immobile = ImmobileChemistry(mock, "immobile.yaml")
        with pytest.raises(ValueError, match="found 2"):
            immobile._find_ist_addresses()


class TestImmobileWaterContent:
    """Test suite for theta_im = VOLFRAC * POROSITY of the IST packages."""

    def test_product_of_volfrac_and_porosity(self):
        values = {
            "GWT_CL/IST_0/VOLFRAC": [0.2, 0.0],
            "GWT_CL/IST_0/POROSITY": [0.4, 0.4],
            "GWT_CHARGE/IST_0/VOLFRAC": [0.2, 0.0],
            "GWT_CHARGE/IST_0/POROSITY": [0.4, 0.4],
        }
        immobile = _make_immobile(_make_mock_mf6rtm(nxyz=2, values=values), theta_im=(0.0, 0.0))
        theta_im = immobile._immobile_water_content()
        np.testing.assert_allclose(theta_im, [0.08, 0.0])

    def test_different_models_raise(self):
        values = {
            "GWT_CL/IST_0/VOLFRAC": [0.2],
            "GWT_CL/IST_0/POROSITY": [0.4],
            "GWT_CHARGE/IST_0/VOLFRAC": [0.1],
            "GWT_CHARGE/IST_0/POROSITY": [0.4],
        }
        immobile = _make_immobile(_make_mock_mf6rtm(nxyz=1, values=values), theta_im=(0.0,))
        with pytest.raises(ValueError, match="different immobile water contents"):
            immobile._immobile_water_content()


class TestReactionMask:
    """Test suite for the cells that react in the immobile water."""

    def test_cells_with_immobile_water_react(self):
        immobile = _make_immobile(_make_mock_mf6rtm())
        np.testing.assert_array_equal(immobile.mask, [1.0, 0.0, 1.0, 1.0])

    def test_no_react_cells_excluded(self):
        mock = _make_mock_mf6rtm()
        mock.no_react_idx = np.array([3])
        immobile = _make_immobile(mock)
        np.testing.assert_array_equal(immobile.mask, [1.0, 0.0, 1.0, 0.0])


class TestCheckComponents:
    """Test suite for matching mobile and immobile component lists."""

    def test_same_components_pass(self):
        immobile = _make_immobile(_make_mock_mf6rtm())
        immobile._check_components()

    def test_different_components_raise(self):
        immobile = _make_immobile(_make_mock_mf6rtm())
        immobile.phreeqcbmi.components = ["Cl", "Na"]
        with pytest.raises(ValueError, match="components differ"):
            immobile._check_components()


class TestChargeOffset:
    """Test suite for the charge offset on the CIMNEW read and write."""

    def test_read_removes_offset(self):
        values = {"GWT_CL/IST_0/CIMNEW": [1.0] * 4, "GWT_CHARGE/IST_0/CIMNEW": [5.0] * 4}
        mock = _make_mock_mf6rtm(values=values)
        mock.charge_offset = 2.0
        conc = _make_immobile(mock)._read_cimnew()
        np.testing.assert_allclose(conc[1], [3.0] * 4)
        np.testing.assert_allclose(conc[0], [1.0] * 4)

    def test_write_adds_offset(self):
        mock = _make_mock_mf6rtm()
        mock.charge_offset = 2.0
        _make_immobile(mock)._write_cimnew(np.array([[1.0] * 4, [3.0] * 4]))
        np.testing.assert_allclose(mock.memory["GWT_CHARGE/IST_0/CIMNEW"], [5.0] * 4)
        np.testing.assert_allclose(mock.memory["GWT_CL/IST_0/CIMNEW"], [1.0] * 4)


class TestReact:
    """Test suite for one reaction step of the immobile water."""

    def _react(self, mock, reacted_mol_l):
        immobile = _make_immobile(mock)
        immobile.phreeqcbmi.GetConcentrations.return_value = reacted_mol_l
        immobile.react(dt=0.1, time=1.0)
        return immobile

    def test_reacted_cells_written_skipped_cells_kept(self):
        values = {"GWT_CL/IST_0/CIMNEW": [1.0, 2.0, 3.0, 4.0], "GWT_CHARGE/IST_0/CIMNEW": [0.0] * 4}
        mock = _make_mock_mf6rtm(values=values)
        reacted = np.array([0.5, 9.0, 1.5, 2.0, 0.0, 0.0, 0.0, 0.0]) / 1000.0  # mol/L
        self._react(mock, reacted)
        np.testing.assert_allclose(mock.memory["GWT_CL/IST_0/CIMNEW"], [0.5, 2.0, 1.5, 2.0])

    def test_mask_and_time_passed_to_phreeqcrm(self):
        values = {"GWT_CL/IST_0/CIMNEW": [1.0] * 4, "GWT_CHARGE/IST_0/CIMNEW": [0.0] * 4}
        mock = _make_mock_mf6rtm(values=values)
        immobile = self._react(mock, np.zeros(8))
        call = immobile.phreeqcbmi._solve_phreeqcrm.call_args
        assert call.args[0] == 0.1
        assert call.kwargs["time"] == 1.0
        np.testing.assert_array_equal(call.kwargs["diffmask"], [1.0, 0.0, 1.0, 1.0])

    def test_min_concentration_floor_not_on_charge(self):
        values = {"GWT_CL/IST_0/CIMNEW": [-1.0] * 4, "GWT_CHARGE/IST_0/CIMNEW": [-1.0] * 4}
        mock = _make_mock_mf6rtm(values=values)
        mock.min_concentration = 1e-30
        immobile = self._react(mock, np.zeros(8))
        sent = immobile.phreeqcbmi.SetConcentrations.call_args.args[0]
        assert sent[:4].min() > 0.0
        np.testing.assert_allclose(sent[4:], [-1.0e-3] * 4)


class TestStartingWater:
    """Test suite for the starting immobile water taken from the immobile YAML."""

    def test_yaml_concentrations_written(self):
        values = {"GWT_CL/IST_0/CIMNEW": [0.0] * 4, "GWT_CHARGE/IST_0/CIMNEW": [0.0] * 4}
        mock = _make_mock_mf6rtm(values=values)
        immobile = _make_immobile(mock)
        immobile.phreeqcbmi.GetConcentrations.return_value = np.array([2e-3] * 4 + [0.0] * 4)
        with pytest.warns(UserWarning, match="IST CIM replaced"):
            immobile._set_starting_water()
        np.testing.assert_allclose(mock.memory["GWT_CL/IST_0/CIMNEW"], [2.0] * 4)

    def test_no_message_when_equal(self):
        values = {"GWT_CL/IST_0/CIMNEW": [2.0] * 4, "GWT_CHARGE/IST_0/CIMNEW": [0.0] * 4}
        mock = _make_mock_mf6rtm(values=values)
        immobile = _make_immobile(mock)
        immobile.phreeqcbmi.GetConcentrations.return_value = np.array([2e-3] * 4 + [0.0] * 4)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            immobile._set_starting_water()


class TestYamlPath:
    """Test suite for the immobile YAML path."""

    def test_relative_path_from_model_folder(self, tmp_path):
        mock = _make_mock_mf6rtm()
        mock.wd = tmp_path
        immobile = ImmobileChemistry(mock, "immobile/mf6rtm.yaml")
        assert immobile.yaml == tmp_path / "immobile" / "mf6rtm.yaml"

    def test_missing_yaml_raises(self, tmp_path):
        mock = _make_mock_mf6rtm()
        mock.wd = tmp_path
        immobile = ImmobileChemistry(mock, "missing.yaml")
        with pytest.raises(FileNotFoundError, match="Immobile YAML"):
            immobile._build_phreeqcbmi()


class TestDdmtConfig:
    """Test suite for the [ddmt] section of mf6rtm.toml."""

    def test_default_is_off(self):
        config = MF6RTMConfig()
        assert config.ddmt["immobile_yaml"] is None

    def test_round_trip(self):
        config = MF6RTMConfig.from_dict({"ddmt": {"immobile_yaml": "immobile/mf6rtm.yaml"}})
        assert config.ddmt["immobile_yaml"] == "immobile/mf6rtm.yaml"
        assert config.to_dict()["ddmt"] == {"immobile_yaml": "immobile/mf6rtm.yaml"}

    def test_not_written_when_off(self):
        assert "ddmt" not in MF6RTMConfig().to_dict()
