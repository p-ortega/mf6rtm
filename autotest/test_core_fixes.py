"""Regression tests for core mf6rtm bug fixes."""
import copy
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from mf6rtm import utils
from mf6rtm.config import MF6RTMConfig
from mf6rtm.io.externalio import Regenerator, SelectedOutput, ic_position
from mf6rtm.mup3d.base import EquilibriumPhases, ExchangePhases, KineticPhases, Mup3d, Solutions
from mf6rtm.simulation.discretization import grid_dimensions
from mf6rtm.simulation.mf6api import Mf6API
from mf6rtm.simulation.phreeqcbmi import PhreeqcBMI
from mf6rtm.simulation.solver import Mf6RTM


class TestFillMissingMineralsAndGridMapping:
    def test_fill_missing_minerals_does_not_mutate_input(self):
        raw = {
            0: {"Goethite": {"m0": 1.0, "si": 0.9}},
            1: {"Pyrite": {"m0": 2.0, "si": 1.8}},
        }
        snapshot = copy.deepcopy(raw)
        filled = utils.fill_missing_minerals(raw)
        assert raw == snapshot
        assert filled[0]["Pyrite"] == {"m0": 0.0, "si": 0.0}
        assert filled[1]["Goethite"] == {"m0": 0.0, "si": 0.0}

    def test_fill_missing_minerals_preserves_non_numeric_kinetic_fields(self):
        raw = {
            0: {"Pyrite": {"m0": 0.1, "parms": [1e-5, 2.0], "formula": "FeS2", "steps": [10, 20]}},
            1: {"Calcite": {"m0": 0.2, "parms": [3e-5]}},
        }
        filled = utils.fill_missing_minerals(raw)
        assert filled[1]["Pyrite"]["m0"] == 0.0
        assert filled[1]["Pyrite"]["parms"] == [1e-5, 2.0]
        assert filled[1]["Pyrite"]["formula"] == "FeS2"
        assert filled[1]["Pyrite"]["steps"] == [10, 20]
        assert filled[1]["Pyrite"]["parms"] is not raw[0]["Pyrite"]["parms"]
        assert filled[0]["Calcite"]["m0"] == 0.0
        assert filled[0]["Calcite"]["parms"] == [3e-5]

    def test_equilibrium_phases_does_not_inject_unlisted_phases(self):
        eq_df = pd.DataFrame({
            "block": [1, 2],
            "phase": ["Calcite", "Gypsum"],
            "si": [0.0, -0.5],
            "m0": [1.0, 2.0],
        })
        eq = EquilibriumPhases(eq_df, ic=np.array([[[1, 2]]]))
        assert list(eq.data[0].keys()) == ["Calcite"]
        assert list(eq.data[1].keys()) == ["Gypsum"]

    def test_equilibrium_phases_dict_does_not_mutate_or_inject(self):
        raw = {
            0: {"Calcite": {"m0": 1.0, "si": 0.0}},
            1: {"Gypsum": {"m0": 2.0, "si": -0.5}},
        }
        snapshot = copy.deepcopy(raw)
        with pytest.warns(DeprecationWarning):
            eq = EquilibriumPhases(raw)
        assert raw == snapshot
        assert "Gypsum" not in eq.data[0]
        assert "Calcite" not in eq.data[1]

    def test_kinetic_phases_does_not_inject_unlisted_rates(self):
        kin_df = pd.DataFrame({
            "block": [1, 2],
            "rate": ["Calcite", "Pyrite"],
            "m0": [1.0, 2.0],
            "parm1": [1e-5, 2e-5],
            "formula": ["CaCO3", "FeS2"],
        })
        kin = KineticPhases(kin_df, ic=np.array([[[1, 2]]]))
        assert list(kin.data[0].keys()) == ["Calcite"]
        assert list(kin.data[1].keys()) == ["Pyrite"]

    def test_kinetic_phases_dict_does_not_inject_invalid_zero_fields(self):
        raw = {
            0: {"Pyrite": {"m0": 0.1, "parms": [1e-5, 2.0], "formula": "FeS2"}},
            1: {"Calcite": {"m0": 0.2, "parms": [3e-5]}},
        }
        snapshot = copy.deepcopy(raw)
        with pytest.warns(DeprecationWarning):
            kin = KineticPhases(raw)
        assert raw == snapshot
        assert "Calcite" not in kin.data[0]
        assert "Pyrite" not in kin.data[1]

    def test_map_species_property_to_grid_defaults_missing_species_to_zero(self):
        data_dict = {
            0: {"Calcite": {"m0": 1.5, "si": 0.0}},
            1: {"Gypsum": {"m0": 2.5, "si": -0.2}},
        }
        ic_array = np.array([[[1, 2, 1, 2]]])
        result = utils.map_species_property_to_grid(data_dict, ic_array, "Calcite", "m0")
        np.testing.assert_allclose(result, np.array([[[1.5, 0.0, 1.5, 0.0]]]))

    def test_map_species_property_to_grid_still_raises_for_missing_property(self):
        data_dict = {0: {"Calcite": {"m0": 1.5}}}
        ic_array = np.array([[[1]]])
        with pytest.raises(KeyError, match="Property 'si' not found"):
            utils.map_species_property_to_grid(data_dict, ic_array, "Calcite", "si")

    def test_write_external_files_layered_zeros_absent_zones_without_mutating(self, tmp_path):
        with pytest.warns(DeprecationWarning):
            sol = Solutions({"Ca": [1.0], "pH": [7.0]})
        sol.set_ic(1)
        model = Mup3d(solutions=sol, nlay=1, nrow=1, ncol=2)
        model.set_wd(str(tmp_path))
        eq_df = pd.DataFrame({
            "block": [1, 2],
            "phase": ["Calcite", "Gypsum"],
            "si": [0.0, -0.5],
            "m0": [1.25, 2.5],
        })
        eq = EquilibriumPhases(eq_df, ic=np.array([[[1, 2]]]))
        model.set_equilibrium_phases(eq)
        model.write_external_files_layered(internals=["equilibrium_phases"], property_to_write=["m0"])

        calcite_vals = np.loadtxt(tmp_path / "equilibrium_phases.Calcite.m0.layer1.txt")
        gypsum_vals = np.loadtxt(tmp_path / "equilibrium_phases.Gypsum.m0.layer1.txt")
        np.testing.assert_allclose(calcite_vals, [1.25, 0.0])
        np.testing.assert_allclose(gypsum_vals, [0.0, 2.5])
        assert "Gypsum" not in model.equilibrium_phases.data[0]
        assert "Calcite" not in model.equilibrium_phases.data[1]

    def test_warn_helpers_check_sparse_blocks_beyond_first(self):
        with pytest.warns(DeprecationWarning):
            sol = Solutions({"Ca": [1.0], "pH": [7.0]})
        sol.set_ic(1)
        model = Mup3d(solutions=sol, nlay=1, nrow=1, ncol=3)
        eq_df = pd.DataFrame({
            "block": [1, 2, 3],
            "phase": ["Calcite", "Gypsum", "Gypsum"],
            "si": [0.0, -0.5, 0.2],
            "m0": [1.0, 1.0, 1.0],
        })
        model.set_equilibrium_phases(EquilibriumPhases(eq_df, ic=np.array([[[1, 2, 3]]])))
        with pytest.warns(UserWarning, match="si differs between blocks for Gypsum$"):
            model._warn_si_differs_between_blocks()

        kin_df = pd.DataFrame({
            "block": [1, 2, 3],
            "rate": ["Calcite", "Pyrite", "Pyrite"],
            "m0": [1.0, 1.0, 1.0],
            "parm1": [1.0, 1.0, 2.0],
        })
        model.set_phases(KineticPhases(kin_df, ic=np.array([[[1, 2, 3]]])))
        with pytest.warns(UserWarning, match="parms of blocks other than the first for Pyrite"):
            model._warn_externalio_exchange_and_kinetics()


class TestWriteInternalParameters:
    def _make_model(self):
        with pytest.warns(DeprecationWarning):
            sol = Solutions({"Ca": [1.0], "pH": [7.0]})
        sol.set_ic(1)
        return Mup3d(solutions=sol, nlay=1, nrow=1, ncol=2)

    def test_handles_non_zero_based_keys_and_zone_specific_phases(self):
        model = self._make_model()
        with pytest.warns(DeprecationWarning):
            eq = EquilibriumPhases({
                1: {"Calcite": {"m0": 1.0, "si": -0.2}},
                2: {"Gypsum": {"m0": 2.0, "si": 0.4}},
            })
        model.equilibrium_phases = eq
        model.write_internal_parameters()
        cfg = model.config.to_dict()
        assert cfg["equilibrium_phases"]["si"]["Calcite"] == pytest.approx(-0.2)
        assert cfg["equilibrium_phases"]["si"]["Gypsum"] == pytest.approx(0.4)

    def test_does_not_share_mutable_default_internals(self):
        import inspect

        sig = inspect.signature(Mup3d.write_internal_parameters)
        assert sig.parameters["internals"].default is None


class TestCreateComponentModelDict:
    @pytest.mark.parametrize("components, models, expected, expected_cons", [
        (["Ca", "Cl"], ["gwt_ca", "gwt_cl"], {"Ca": "gwt_ca", "Cl": "gwt_cl"}, []),
        (["Ca", "Na"], ["ca", "na"], {"Ca": "ca", "Na": "na"}, []),
        (["Mg", "Mn"], ["gwt_mg", "gwt_mn"], {"Mg": "gwt_mg", "Mn": "gwt_mn"}, []),
        (["Fe", "F"], ["gwt_fe", "gwt_f"], {"Fe": "gwt_fe", "F": "gwt_f"}, []),
        (["Na", "N"], ["gwt_na", "gwt_n"], {"Na": "gwt_na", "N": "gwt_n"}, []),
        (["Ca", "Cl", "Charge"], ["gwt_ca", "gwt_cl", "gwt_ch"],
         {"Ca": "gwt_ca", "Cl": "gwt_cl", "Charge": "gwt_ch"}, []),
        (["Ca", "Cl"], ["gwt_ca", "gwt_cl", "tracer"],
         {"Ca": "gwt_ca", "Cl": "gwt_cl"}, ["tracer"]),
        (["Ca"], ["gwt_ca"], {"Ca": "gwt_ca"}, []),
    ])
    def test_prefix_matching(self, components, models, expected, expected_cons):
        mock = MagicMock()
        mock.phreeqcbmi.get_value_ptr.return_value = np.array(components)
        mock.mf6api.sim.model_names = models
        mock.mf6api.sim.get_model.side_effect = lambda name: MagicMock(model_type="gwt6")
        comp_dict, cons = Mf6RTM._create_component_model_dict(mock)
        assert comp_dict == expected
        assert sorted(cons) == sorted(expected_cons)


class TestWriteMlArraysIndexing:
    def test_uses_sout_headers_not_soutdf_columns(self, tmp_path):
        mock = MagicMock()
        mock.wd = str(tmp_path)
        mock.nxyz = 2
        mock.ctime = 3.0
        mock.get_saturation_from_mf6.return_value = np.array([1.0, 0.5])
        mock.phreeqcbmi.components = ["Ca"]
        mock.phreeqcbmi.ncomps = 1
        # Raw GetSelectedOutput has only 2 rows: pH, pe
        mock.phreeqcbmi.sout_headers = ["pH", "pe"]
        # soutdf has spatial columns inserted after time_d, shifting pH/pe by 5
        mock.phreeqcbmi.soutdf = pd.DataFrame(
            columns=["time_d", "cell", "layer", "row", "col", "pH", "pe"]
        )
        raw_sout = np.array([7.1, 7.2, 4.1, 4.2])  # row 0 = pH, row 1 = pe
        mock.phreeqcbmi.GetSelectedOutput.return_value = raw_sout

        so = SelectedOutput(mock)
        conc = np.array([[0.1, 0.2]])
        so.write_ml_arrays(conc, iter=0, add_var_names=["pH", "pe"], fname="_feat.csv")

        df = pd.read_csv(tmp_path / "_feat.csv")
        assert list(df.columns) == ["time", "cell", "saturation", "Ca", "pH", "pe"]
        np.testing.assert_allclose(df["pH"], [7.1, 7.2])
        np.testing.assert_allclose(df["pe"], [4.1, 4.2])


class TestChargeOffsetNoViewMutation:
    def test_transfer_array_to_mf6_does_not_mutate_returned_charge(self):
        mock = MagicMock()
        mock.nxyz = 2
        mock.charge_offset = 10.0
        mock.phreeqcbmi.ncomps = 2
        mock.phreeqcbmi.components = ["Ca", "Charge"]
        mock.component_model_dict = {"Ca": "gwt_ca", "Charge": "gwt_charge"}
        mock._check_previous_conc_exists.return_value = False
        mock._get_cdlbl_vect.return_value = np.array([1e-3, 2e-3, -1e-4, 3e-4])

        captured = {}
        mock.mf6api.set_value.side_effect = lambda key, val: captured.__setitem__(key, val.copy())

        returned = Mf6RTM._transfer_array_to_mf6(mock)
        # MF6 receives charge + offset
        np.testing.assert_allclose(captured["GWT_CHARGE/X"], [-0.1 + 10.0, 0.3 + 10.0])
        # Returned array saved as previous_iteration_conc remains un-offset
        np.testing.assert_allclose(returned[1], [-0.1, 0.3])


class TestMF6RTMConfigAndEmulator:
    def test_get_tsteps_for_period_and_is_reaction_tstep(self):
        cfg = MF6RTMConfig(reactive_timing="user", reactive_tsteps=[(1, 1), (1, 10), (2, 5)])
        assert cfg.get_tsteps_for_period(1) == [1, 10]
        assert cfg.get_tsteps_for_period(2) == [5]
        assert cfg.is_reaction_tstep(1, 10) is True
        assert cfg.is_reaction_tstep(1, 2) is False
        cfg._validate_config()
        # After validation entries are lists [kper, kstp]
        assert cfg.is_reaction_tstep(1, 10) is True
        assert cfg.is_reaction_tstep(2, 5) is True

    def test_from_dict_emulator_defaults_false_and_preserves_solver_keys(self):
        cfg = MF6RTMConfig.from_dict({
            "emulator": {},
            "solver": {"min_concentration": 1e-9, "custom_param": 42},
        })
        assert cfg.emulator["training_data"] is False
        assert cfg.emulator["feature_variables"] == []
        assert cfg.emulator["target_variables"] == []
        assert cfg.solver["custom_param"] == 42

    def test_solver_reads_nested_emulator_dict(self):
        mock = MagicMock()
        mock.config = MF6RTMConfig(
            emulator_training_data=True,
            emulator_target_variables=["pH"],
            emulator_feature_variables=["Ca", "Cl"],
        )
        mock.set_emulator_output_add_variables.side_effect = (
            lambda: Mf6RTM.set_emulator_output_add_variables(mock)
        )
        Mf6RTM.set_emulator_training(mock)
        assert mock.ml_output is True
        assert mock.selected_output.target_var == ["pH"]
        assert mock.selected_output.feat_var == ["Ca", "Cl"]


class TestAddChargeFlagEdgeCases:
    def test_does_not_match_solution_master_species_or_prefix_species_or_duplicate_case(self):
        script = (
            "SOLUTION_MASTER_SPECIES\n"
            "    C CO3-2 2.0 12.011 12.011\n"
            "    Ca Ca+2 0.0 40.08 40.08\n"
            "END\n"
            "SOLUTION 1\n"
            "    Ca 1.0\n"
            "    Cl 2.0\n"
            "    C 0.5\n"
            "END\n"
            "SOLUTION 2\n"
            "    C 0.5 CHARGE\n"
            "END"
        )
        modified = utils.add_charge_flag_to_species_in_solution(script, ["C"])
        lines = modified.splitlines()
        assert lines[1] == "    C CO3-2 2.0 12.011 12.011"
        assert lines[5] == "    Ca 1.0"
        assert lines[6] == "    Cl 2.0"
        assert lines[7] == "    C 0.5 charge"
        assert lines[10] == "    C 0.5 CHARGE"

    def test_no_mutable_default_species(self):
        import inspect

        sig = inspect.signature(utils.add_charge_flag_to_species_in_solution)
        assert sig.parameters["species"].default is None


class TestRegeneratorFixes:
    def _make_reg(self, wd, config, nlay=2, nxyz=2, file_data=None):
        reg = Regenerator.__new__(Regenerator)
        reg.wd = str(wd)
        reg.phinp = "phinp.dat"
        reg.yamlfile = os.path.join(str(wd), "mf6rtm.yaml")
        reg.config = config
        reg.nlay = nlay
        reg.nxyz = nxyz
        if file_data is not None:
            reg.file_data = file_data
        (wd / "phinp.dat").write_text("SOLUTION 1\nEND\n")
        return reg

    def test_validate_external_files_checks_every_layer(self, tmp_path):
        # Layer 1 missing, layer 2 present -> must raise FileNotFoundError
        (tmp_path / "equilibrium_phases.Calcite.m0.layer2.txt").write_text("1.0\n")
        reg = self._make_reg(tmp_path, {"equilibrium_phases": {"names": ["Calcite"]}}, nlay=2)
        with pytest.raises(FileNotFoundError, match="layer1"):
            reg.validate_external_files()

    def test_ic_position_contains_surfaces_phases(self):
        assert ic_position["surfaces_phases"] == 3

    def test_update_yaml_accepts_surfaces_phases_and_sets_full_yaml_path(self, tmp_path):
        reg = self._make_reg(tmp_path, {"surfaces_phases": {"names": ["Hfo_w"]}}, nlay=1, nxyz=2)
        reg.regenerated_phinp = str(tmp_path / "_phinp.dat")
        (tmp_path / "_phinp.dat").write_text("SOLUTION 1\nEND\n")
        fake_yrm = MagicMock()
        ic1 = np.full(14, -1, dtype=int)
        with patch("mf6rtm.io.externalio.load_yaml_to_phreeqcrm", return_value=(fake_yrm, ic1)), \
             patch("mf6rtm.io.externalio.read_output_vars", return_value=[]):
            updated_ic = reg.update_yaml(filename="_mf6rtm.yaml")
        assert os.path.isabs(reg.yamlfile)
        assert reg.yamlfile == os.path.join(str(tmp_path), "_mf6rtm.yaml")
        # Column 3 (surface slot) in Fortran-flattened ic1 is positions 6..7
        np.testing.assert_array_equal(updated_ic[6:8], [1, 2])

    def test_generate_kinetic_phases_blocks_includes_steps(self, tmp_path):
        config = {"kinetic_phases": {
            "names": ["Pyrite"],
            "parms": {"Pyrite": [1e-5]},
            "formula": {"Pyrite": "FeS2"},
            "steps": {"Pyrite": [10.0, 20.0]},
        }}
        file_data = {"kinetic_phases": {"Pyrite": np.array([0.1, 0.2])}}
        reg = self._make_reg(tmp_path, config, nlay=1, nxyz=2, file_data=file_data)
        blocks = reg.generate_kinetic_phases_blocks()
        assert "-steps 1.00000e+01 2.00000e+01" in blocks[0]

    def test_generate_exchange_phases_blocks_uses_configured_equilibrate(self, tmp_path):
        config = {"exchange_phases": {"names": ["X"], "equilibrate": [2, 3]}}
        file_data = {"exchange_phases": {"X": np.array([0.1, 0.2])}}
        reg = self._make_reg(tmp_path, config, nlay=1, nxyz=2, file_data=file_data)
        blocks = reg.generate_exchange_phases_blocks()
        assert "-equilibrate 2" in blocks[0]
        assert "-equilibrate 3" in blocks[1]


class TestMediumFixes:
    def test_discretization_catches_not_implemented_error(self):
        api = MagicMock()
        api.grid_type = "DISU"
        with pytest.raises(ValueError, match="DISU"):
            grid_dimensions(api)

    def test_generate_solution_block_accepts_numpy_array_temp(self):
        script = utils.generate_solution_block({"Ca": 1.0}, 1, temp=np.array([15.0, 22.5]))
        assert "temp 22.5\n" in script

    def test_generate_surface_block_no_mutable_default(self):
        import inspect

        sig = inspect.signature(utils.generate_surface_block)
        assert sig.parameters["options"].default is None

    def test_phreeqcbmi_does_not_mutate_sat_now(self):
        bmi = PhreeqcBMI.__new__(PhreeqcBMI)
        bmi.sat_now = np.array([1.0, 1.0, 1.0])
        bmi.kper = 1
        bmi.kstp = 1
        bmi.GetTimeConversion = lambda: 1.0
        bmi.SetTime = lambda t: None
        bmi.SetTimeStep = lambda dt: None
        sent = {}
        bmi.SetSaturation = lambda s: sent.__setitem__("sat", np.array(s, copy=True))
        bmi.SetSelectedOutputOn = lambda flag: 0
        bmi.SetPrintChemistryOn = lambda *a: 0
        bmi.LogMessage = lambda m: None
        bmi.SetScreenOn = lambda flag: None
        bmi.update = lambda: None

        bmi._solve_phreeqcrm(1.0, diffmask=np.array([1, 0, 1]), time=1.0)
        np.testing.assert_array_equal(sent["sat"], [1.0, 0.0, 1.0])
        np.testing.assert_array_equal(bmi.sat_now, [1.0, 1.0, 1.0])

    def test_timing_print_uses_seconds_not_minutes_divided_by_60(self, capsys):
        from datetime import datetime, timedelta

        t0 = datetime(2026, 1, 1, 0, 0, 0)
        t1 = t0 + timedelta(seconds=95)  # 1 min 35 sec

        bmi = PhreeqcBMI.__new__(PhreeqcBMI)
        bmi.sat_now = np.array([1.0])
        bmi.kper = 1
        bmi.kstp = 1
        bmi.GetTimeConversion = lambda: 1.0
        bmi.SetTime = lambda t: None
        bmi.SetTimeStep = lambda dt: None
        bmi.SetSaturation = lambda s: None
        bmi.SetSelectedOutputOn = lambda flag: 0
        bmi.SetPrintChemistryOn = lambda *a: 0
        bmi.LogMessage = lambda m: None
        bmi.SetScreenOn = lambda flag: None
        bmi.update = lambda: None

        with patch("mf6rtm.simulation.phreeqcbmi.datetime") as mock_dt:
            mock_dt.now.side_effect = [t0, t1]
            bmi._solve_phreeqcrm(1.0, diffmask=None, time=1.0)
        out = capsys.readouterr().out
        assert "1 min" in out and "3.50e+01 sec" in out

        api = Mf6API.__new__(Mf6API)
        api.nsln = 1
        api.num_fails = 0
        api.prepare_solve = lambda sln: None
        api.get_var_address = lambda *a: a
        api.get_value = lambda addr: 1 if addr[0] == "MXITER" else [1]
        api.solve = lambda sln: True
        api.finalize_solve = lambda sln: None
        with patch("mf6rtm.simulation.mf6api.datetime") as mock_dt:
            mock_dt.now.side_effect = [t0, t1, t1]
            api._solve_gwt()
        out = capsys.readouterr().out
        assert "1 min" in out and "3.50e+01 sec" in out

    def test_mup3d_init_handles_list_solutions_ic(self):
        with pytest.warns(DeprecationWarning):
            sol = Solutions({"Ca": [1.0]})
        sol.ic = [[[1, 1]]]
        model = Mup3d(solutions=sol, nlay=1, nrow=1, ncol=2)
        assert isinstance(model.solutions.ic, np.ndarray)
        assert model.solutions.ic.shape == (1, 1, 2)

        with pytest.warns(DeprecationWarning):
            sol_bad = Solutions({"Ca": [1.0]})
        sol_bad.ic = [1, 1]
        with pytest.raises(AssertionError, match="Initial conditions array"):
            Mup3d(solutions=sol_bad, nlay=1, nrow=1, ncol=2)

    def test_selected_output_does_not_clobber_residence_time_or_lifetime(self, tmp_path):
        mock = MagicMock()
        mock.wd = str(tmp_path)
        mock.nxyz = 2
        mock.ctime = 99.0
        mock._check_inactive_cells_exist.return_value = False
        mock.phreeqcbmi.sout_headers = ["residence_time", "lifetime", "pH"]
        mock.phreeqcbmi.GetSelectedOutput.return_value = np.array(
            [1.5, 2.5, 10.0, 20.0, 7.0, 7.5]
        )
        so = SelectedOutput(mock)
        with patch("mf6rtm.io.externalio.grid_dimensions", return_value=(1, 1, 2)):
            so._write_sout_headers()
            so._get_selected_output()

        header = (tmp_path / "sout.csv").read_text().splitlines()[0]
        assert header == "time_d,cell,layer,row,col,residence_time,lifetime,pH"
        np.testing.assert_allclose(so._current_soutdf["time_d"], [99.0, 99.0])
        np.testing.assert_allclose(so._current_soutdf["residence_time"], [1.5, 2.5])
        np.testing.assert_allclose(so._current_soutdf["lifetime"], [10.0, 20.0])
