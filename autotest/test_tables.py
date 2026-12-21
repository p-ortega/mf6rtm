"""Tests for table input to Solutions and EquilibriumPhases (#38, #90)."""
import io
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mf6rtm import utils
from mf6rtm.mup3d import (ChemStress, EquilibriumPhases, ExchangePhases, KineticPhases, Mup3d,
                          Solutions, SurfacePhases, tables)

DATA = Path(__file__).resolve().parent.parent / "docs" / "tutorials" / "data"
DATABASE = str(DATA / "tut01_datab.dat")


def tut01_solution_tables(with_ph=True):
    """Tutorial 01 solutions as components and settings tables.

    With ``with_ph=False`` the components table has only the four element
    rows, which keeps per-row test changes short.
    """
    components = pd.DataFrame({
        "block": [1, 1, 2, 2],
        "element": ["C(+4)", "Ca", "Cl", "Mg"],
        "conc": [1.23e-4, 1.23e-4, 2e-3, 1e-3],
    })
    if with_ph:
        components = pd.concat([components, pd.DataFrame({
            "block": [1, 1, 2, 2],
            "element": ["pH", "pe", "pH", "pe"],
            "conc": [9.91, 4.0, 7.0, 4.0],
        })], ignore_index=True)
    settings = pd.DataFrame({
        "block": [1, 2],
        "note": ["background", "inflow"],
    })
    return components, settings


def tut01_eq_table():
    return pd.DataFrame({
        "block": [1, 1],
        "phase": ["Calcite", "Dolomite"],
        "si": [0.0, 0.0],
        "m0": [1.220625e-4, 0.0],
    })


def build_model(wd, solutions, eq_phases=None, ncol=4):
    model = Mup3d("tables", solutions, nlay=1, nrow=1, ncol=ncol)
    model.set_wd(str(wd))
    model.set_database(DATABASE)
    if eq_phases is not None:
        model.set_equilibrium_phases(eq_phases)
    return model


def regenerate(model):
    """Run the externalio Regenerator on the files written by ``model.initialize()``.

    It bypasses the MODFLOW 6 setup of ``Regenerator.__init__`` and returns the
    Regenerator and the regenerated script.
    """
    from mf6rtm.config import MF6RTMConfig
    from mf6rtm.io.externalio import Regenerator
    reg = Regenerator.__new__(Regenerator)
    reg.wd = str(model.wd)
    reg.phinp = "phinp.dat"
    reg.yamlfile = os.path.join(reg.wd, "mf6rtm.yaml")
    reg.config = MF6RTMConfig.from_toml_file(os.path.join(reg.wd, "mf6rtm.toml")).to_dict()
    reg.grid_shape = model.grid_shape
    reg.nlay = model.nlay
    reg.nxyz = model.nxyz
    return reg, reg.generate_new_script()


def phreeqc_accepts(script):
    """Check that PHREEQC reads a script without errors."""
    import phreeqcrm
    rm = phreeqcrm.PhreeqcRM(1, 1)
    rm.LoadDatabase(DATABASE)
    status = rm.RunString(False, True, False, script)
    assert status == 0, rm.GetErrorString()


def script_blocks(script, keyword):
    """Return the lines of each ``keyword`` block, keyed by its header line."""
    blocks, current = {}, None
    for line in script.splitlines():
        if line.startswith(keyword + " "):
            current = line
            blocks[current] = []
        elif line.strip() == "END":
            current = None
        elif current is not None:
            blocks[current].append(line.strip())
    return blocks


# ==================== Solutions ====================

class TestSolutionsTable:

    def test_table_matches_dict_input(self, tmp_path):
        """Tutorial 01 chemistry gives the same initial state from both inputs."""
        components, settings = tut01_solution_tables()
        table_model = build_model(tmp_path / "table", Solutions(components, settings, ic=1),
                                  EquilibriumPhases(tut01_eq_table(), ic=1))
        table_model.initialize()

        with pytest.warns(DeprecationWarning):
            solutions = Solutions({
                "pH": [9.91, 7.0], "pe": [4.0, 4.0],
                "C(+4)": [1.23e-4, 0.0], "Ca": [1.23e-4, 0.0],
                "Cl": [0.0, 2e-3], "Mg": [0.0, 1e-3],
            })
            eq_phases = EquilibriumPhases({1: {
                "Calcite": {"si": 0.0, "m0": 1.220625e-4},
                "Dolomite": {"si": 0.0, "m0": 0.0},
            }})
        solutions.set_ic(1)
        eq_phases.set_ic(1)
        dict_model = build_model(tmp_path / "dict", solutions, eq_phases)
        dict_model.initialize()

        assert table_model.components == dict_model.components
        for name in dict_model.components:
            np.testing.assert_allclose(table_model.sconc[name], dict_model.sconc[name], rtol=1e-12)

    def test_block_numbers_written_as_given(self, tmp_path):
        components, settings = tut01_solution_tables()
        components["block"] = components["block"].map({1: 10, 2: 20})
        settings["block"] = settings["block"].map({1: 10, 2: 20})
        solutions = Solutions(components, settings)
        assert solutions.block_numbers == [10, 20]
        assert solutions.settings[10]["note"] == "background"

        ic = np.array([[[10, 10, 20, 20]]])
        solutions.set_ic(ic)
        model = build_model(tmp_path, solutions)
        model.initialize()

        script = open(model.phinp).read()
        assert "SOLUTION 10 background\n" in script
        assert "SOLUTION 20 inflow\n" in script
        # cells take the chemistry of the solution number in ic
        assert np.all(model.sconc["Ca"][0, 0, :2] > 0)
        assert np.all(model.sconc["Ca"][0, 0, 2:] == 0)
        assert np.all(model.sconc["Mg"][0, 0, 2:] > 0)

    def test_default_ic_is_first_number(self, tmp_path):
        components, settings = tut01_solution_tables()
        components["block"] = components["block"] + 4
        settings["block"] = settings["block"] + 4
        model = build_model(tmp_path, Solutions(components, settings))
        assert np.all(model.solutions.ic == 5)

    def test_undefined_ic_number_raises(self, tmp_path):
        components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, settings, ic=3))
        with pytest.raises(ValueError, match=r"undefined block\(s\) \[3\]"):
            model.initialize()

    @pytest.mark.parametrize("spd", [[3], {1: [2], 2: [3]}])
    def test_chem_stress_undefined_solution_raises(self, tmp_path, spd):
        components, settings = tut01_solution_tables()
        components["block"] = components["block"] * 10        # solutions 10 and 20
        model = build_model(tmp_path, Solutions(components, settings.assign(block=[10, 20]), ic=10))
        model.initialize()
        wel = ChemStress("wel")
        wel.set_spd(spd)
        with pytest.raises(ValueError, match=r"ChemStress 'wel' refers to undefined solution\(s\) \[(2, )?3\]; "
                                             r"defined solutions are \[10, 20\]"):
            model.set_chem_stress(wel)

        wel.set_spd([20])
        model.set_chem_stress(wel)
        assert model.wel.data

    def test_add_charge_flag_name_must_match(self, tmp_path):
        """A name matches an element exactly: "C" is not "C(+4)"."""
        components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        with pytest.warns(UserWarning, match=r"charge flag component 'C' not found in solution\(s\) \[1, 2\]"):
            script = model.generate_phreeqc_script(add_charge_flag="C")
        assert " charge" not in script

    def test_line_options(self, tmp_path):
        components = pd.DataFrame({
            "block": [1, 1, 1, 1],
            "element": ["Ca", "C(+4)", "Cl", "pH"],
            "conc": [1.0, 2.0, 1.0, 7.0],
            "units": ["mmol/kgw", np.nan, np.nan, np.nan],
            "as": [np.nan, "HCO3", np.nan, np.nan],
            "charge": [np.nan, np.nan, np.nan, True],
            "phase": [np.nan, "CO2(g)", np.nan, np.nan],
            "phase_si": [np.nan, -3.5, np.nan, np.nan],
        })
        model = build_model(tmp_path, Solutions(components, ic=1, units="mmol/kgw", temp=10.0))
        script = model.generate_phreeqc_script()
        lines = script_blocks(script, "SOLUTION")["SOLUTION 1"]
        assert lines[:2] == ["units mmol/kgw", "temp 10.0"]
        assert "Ca 1.00000e+00 mmol/kgw" in lines
        assert "C(+4) 2.00000e+00 as HCO3 CO2(g) -3.50000e+00" in lines
        assert "Cl 1.00000e+00" in lines
        assert "pH 7.00000e+00 charge" in lines

    def test_add_charge_flag_on_rows(self, tmp_path):
        """add_charge_flag marks one row per solution, also a keyword pH."""
        components, settings = tut01_solution_tables(with_ph=False)
        model = build_model(tmp_path, Solutions(components, settings, ic=1, pH=7.0))
        blocks = script_blocks(model.generate_phreeqc_script(add_charge_flag=True), "SOLUTION")
        for lines in blocks.values():
            assert [line for line in lines if line.startswith("pH")] == ["pH 7.00000e+00 charge"]
            assert sum(line.endswith(" charge") for line in lines) == 1

        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        blocks = script_blocks(model.generate_phreeqc_script(add_charge_flag="Cl"), "SOLUTION")
        assert "Cl 2.00000e-03 charge" in blocks["SOLUTION 2 inflow"]
        assert not any(line.endswith(" charge") for line in blocks["SOLUTION 1 background"])
        # the stored table entries are not changed
        assert not model.solutions.entries[2]["Cl"]["charge"]

    def test_add_charge_flag_same_row_as_charge_column(self, tmp_path):
        components, settings = tut01_solution_tables()
        components["charge"] = components["element"] == "Cl"
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        blocks = script_blocks(model.generate_phreeqc_script(add_charge_flag="Cl"), "SOLUTION")
        assert sum(line.endswith(" charge") for line in blocks["SOLUTION 2 inflow"]) == 1

    @pytest.mark.parametrize("change, options, match", [
        ({"charge": [False, False, True, False]}, {"pH": 7.0}, "more than one charge balance"),
        ({"charge": [False, False, True, False, False, False, False, False]}, {}, "more than one charge balance"),
        ({"phase": [np.nan] * 6 + ["Calcite", np.nan], "phase_si": [np.nan] * 6 + [0.0, np.nan]}, {},
         "add_charge_flag cannot go on a row with 'phase'"),
    ])
    def test_add_charge_flag_conflicts_raise(self, tmp_path, change, options, match):
        """The flag goes through the table's charge checks instead of editing the script text."""
        components, settings = tut01_solution_tables(with_ph="pH" not in options)
        model = build_model(tmp_path, Solutions(components.assign(**change), settings, ic=1, **options))
        with pytest.raises(ValueError, match=match):
            model.generate_phreeqc_script(add_charge_flag=True)

    def test_add_charge_flag_default_ph_and_missing_species(self, tmp_path):
        components, settings = tut01_solution_tables(with_ph=False)
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            script = model.generate_phreeqc_script(add_charge_flag=True)
        assert script.count("pH 7.00000e+00 charge") == 2

        with pytest.warns(UserWarning, match=r"charge flag component 'Cl' not found in solution\(s\) \[1\]; "
                                             "they are not charge balanced"):
            model.generate_phreeqc_script(add_charge_flag="Cl")

    def test_gfw_and_line_redox(self, tmp_path):
        components = pd.DataFrame({
            "block": [1, 1],
            "element": ["S(6)", "Fe"],
            "conc": [96.0, 0.1],
            "units": ["mg/l", np.nan],
            "gfw": [96.06, np.nan],
            "redox": [np.nan, "O(-2)/O(0)"],
        })
        model = build_model(tmp_path, Solutions(components, ic=1))
        lines = script_blocks(model.generate_phreeqc_script(), "SOLUTION")["SOLUTION 1"]
        assert "S(6) 9.60000e+01 mg/l gfw 9.60600e+01" in lines
        assert "Fe 1.00000e-01 O(-2)/O(0)" in lines

    def test_temperature_full_precision(self, tmp_path):
        components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, settings, ic=1, temp=12.345))
        model.initialize()
        blocks = script_blocks(open(model.phinp).read(), "SOLUTION")
        assert "temp 12.345" in blocks["SOLUTION 1 background"]

    def test_temperature_priority(self, tmp_path):
        components, settings = tut01_solution_tables()
        settings["temp"] = [np.nan, 12.0]

        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        model.set_initial_temp(20.0)
        blocks = script_blocks(model.generate_phreeqc_script(), "SOLUTION")
        assert "temp 20.0" in blocks["SOLUTION 1 background"]
        assert "temp 12.0" in blocks["SOLUTION 2 inflow"]

        model = build_model(tmp_path, Solutions(components, settings, ic=1, temp=15.0))
        model.set_initial_temp(20.0)
        blocks = script_blocks(model.generate_phreeqc_script(), "SOLUTION")
        assert "temp 15.0" in blocks["SOLUTION 1 background"]
        assert "temp 12.0" in blocks["SOLUTION 2 inflow"]

    def test_nan_omitted_zero_written(self, tmp_path):
        components, settings = tut01_solution_tables()
        settings["pressure"] = [np.nan, 0.0]
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        blocks = script_blocks(model.generate_phreeqc_script(), "SOLUTION")
        assert not any(line.startswith("pressure") for line in blocks["SOLUTION 1 background"])
        assert "pressure 0.00000e+00" in blocks["SOLUTION 2 inflow"]

    def test_density_calculate(self, tmp_path):
        components, settings = tut01_solution_tables()
        settings = settings.assign(density=[1.023, 1.0], density_calculate=[True, np.nan])
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        blocks = script_blocks(model.generate_phreeqc_script(), "SOLUTION")
        assert "density 1.02300e+00 calculate" in blocks["SOLUTION 1 background"]
        assert "density 1.00000e+00" in blocks["SOLUTION 2 inflow"]

        # keyword options, with a per-solution density
        model = build_model(tmp_path, Solutions(components, settings.drop(columns="density_calculate"),
                                                ic=1, density_calculate=True))
        blocks = script_blocks(model.generate_phreeqc_script(), "SOLUTION")
        assert "density 1.00000e+00 calculate" in blocks["SOLUTION 2 inflow"]

    @pytest.mark.parametrize("flag, written", [
        ("TRUE", True), (" false ", False), (1, True), (0.0, False), (np.True_, True),
    ])
    def test_density_calculate_flag_values(self, tmp_path, flag, written):
        """Flags read from CSV may be strings or 0/1 rather than bools."""
        components, settings = tut01_solution_tables()
        settings = settings.assign(density=[1.0, 1.0],
                                   density_calculate=pd.Series([flag, np.nan], dtype=object))
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        lines = script_blocks(model.generate_phreeqc_script(), "SOLUTION")["SOLUTION 1 background"]
        assert ("density 1.00000e+00 calculate" in lines) is written

    @pytest.mark.parametrize("settings_change, options, match", [
        ({"density_calculate": [True, np.nan]}, {}, "Solution 1: 'density_calculate' needs a 'density' value"),
        ({}, {"density_calculate": True}, "Solution 1: 'density_calculate' needs a 'density' value"),
        ({"density": [1.0, 1.0], "density_calculate": ["often", np.nan]}, {}, "must be True or False"),
    ])
    def test_invalid_density_calculate(self, settings_change, options, match):
        components, settings = tut01_solution_tables()
        with pytest.raises(ValueError, match=match):
            Solutions(components, settings.assign(**settings_change), **options)

    def test_ph_rows_and_option(self, tmp_path):
        """A solution's pH row overrides the pH option; others use the option."""
        components, settings = tut01_solution_tables(with_ph=False)
        components.loc[len(components)] = [1, "pH", 9.91]
        model = build_model(tmp_path, Solutions(components, settings, ic=1, pH=7.5))
        blocks = script_blocks(model.generate_phreeqc_script(), "SOLUTION")
        assert [line for line in blocks["SOLUTION 1 background"] if line.startswith("pH")] == ["pH 9.91000e+00"]
        assert "pH 7.50000e+00" in blocks["SOLUTION 2 inflow"]

    def test_no_ph_writes_default(self, tmp_path):
        """Without a pH/pe row or option, the PHREEQC defaults 7 and 4 are written."""
        components, settings = tut01_solution_tables(with_ph=False)
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        blocks = script_blocks(model.generate_phreeqc_script(), "SOLUTION")
        for lines in blocks.values():
            assert [line for line in lines if line.startswith(("pH", "pe"))] == [
                "pH 7.00000e+00", "pe 4.00000e+00"]

    @pytest.mark.parametrize("change, match", [
        ({"foo": [1, 1, 2, 2]}, "Unknown column"),
        ({"charge": [True, True, False, False]}, "more than one charge balance"),
        ({"element": ["Ca", "Ca", "Cl", "Mg"]}, "more than once"),
        ({"block": [1, 1, 2, -2]}, "non-negative integers"),
        ({"block": [1, 1, 2, np.nan]}, "non-negative integers, got nan"),
        ({"block": [1, 1, 2, "a"]}, "non-negative integers, got 'a'"),
        ({"conc": pd.Series([1e-4, True, 2e-3, 1e-3], dtype=object)},
         "'conc' for Ca in solution 1 must be a number, got True"),
        ({"phase_si": [0.0, np.nan, np.nan, np.nan]}, "'phase_si' needs 'phase'"),
        ({"as": ["HCO3", np.nan, np.nan, np.nan], "gfw": [61.0, np.nan, np.nan, np.nan]},
         "either 'as' or 'gfw'"),
        ({"charge": [True, False, False, False], "phase": ["Calcite", np.nan, np.nan, np.nan]},
         "either 'charge' or 'phase'"),
        ({"element": ["C(+4)", np.nan, "Cl", "Mg"]}, "Empty 'element'"),
        ({"conc": [1e-4, np.nan, 2e-3, 1e-3]}, "Empty 'conc' for Ca in solution 1"),
        ({"conc": [1e-4, "abc", 2e-3, 1e-3]}, "'conc' for Ca in solution 1 must be a number"),
        ({"gfw": [np.nan, "x", np.nan, np.nan]}, "'gfw' for Ca in solution 1 must be a number"),
    ])
    def test_invalid_components(self, change, match):
        components, settings = tut01_solution_tables(with_ph=False)
        components = components.assign(**change)
        with pytest.raises(ValueError, match=match):
            Solutions(components, settings)

    def test_missing_required_column(self):
        components, _ = tut01_solution_tables()
        with pytest.raises(ValueError, match=r"Missing required column\(s\) \['conc'\]"):
            Solutions(components.drop(columns="conc"))

    def test_ph_in_settings_raises(self):
        components, settings = tut01_solution_tables(with_ph=False)
        with pytest.raises(ValueError, match=r"Unknown column\(s\) \['pH'\] in Solutions settings"):
            Solutions(components, settings.assign(pH=[9.91, 7.0]))

    def test_unknown_option_raises(self):
        components, settings = tut01_solution_tables()
        with pytest.raises(TypeError, match="unknown option"):
            Solutions(components, settings, water=1.0)

    def test_ph_row_with_units_raises(self):
        components, settings = tut01_solution_tables(with_ph=False)
        components = pd.concat([components, pd.DataFrame(
            {"block": [2], "element": ["pH"], "conc": [7.0], "units": ["mol/kgw"]})], ignore_index=True)
        with pytest.raises(ValueError, match=r"pH in solution 2 cannot have \['units'\]"):
            Solutions(components, settings)

    @pytest.mark.parametrize("change, match", [
        ({"block": [1, 1]}, "Block 1 appears more than once in Solutions settings"),
        ({"temp": [25.0, "warm"]}, "'temp' for block 2 in Solutions settings must be a number"),
        ({"pressure": ["high", 1.0]}, "'pressure' for block 1 in Solutions settings must be a number"),
    ])
    def test_invalid_settings(self, change, match):
        components, settings = tut01_solution_tables()
        with pytest.raises(ValueError, match=match):
            Solutions(components, settings.assign(**change))

    def test_non_numeric_option_raises(self):
        components, settings = tut01_solution_tables()
        with pytest.raises(ValueError, match="Solutions option 'temp' must be a number"):
            Solutions(components, settings, temp="warm")

    def test_empty_tables_raise(self):
        components, _ = tut01_solution_tables()
        with pytest.raises(ValueError, match="define no solutions"):
            Solutions(components.iloc[0:0])

    def test_settings_only_solution(self, tmp_path):
        """A solution may have settings but no components (pure water), with a warning."""
        components, settings = tut01_solution_tables()
        settings.loc[len(settings)] = [3, "water"]
        with pytest.warns(UserWarning, match=r"Solution\(s\) \[3\] are in the settings table but not "
                                             r"in the components table; SOLUTION 3 will be written"):
            solutions = Solutions(components, settings, ic=1)
        assert solutions.block_numbers == [1, 2, 3]
        blocks = script_blocks(build_model(tmp_path, solutions).generate_phreeqc_script(), "SOLUTION")
        assert blocks["SOLUTION 3 water"] == [
            "units mol/kgw", "temp 25.0", "pH 7.00000e+00", "pe 4.00000e+00"]

    def test_phase_not_in_database_raises(self, tmp_path):
        components, settings = tut01_solution_tables(with_ph=False)
        components["phase"] = ["Unobtainium", np.nan, np.nan, np.nan]
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        with pytest.raises(AssertionError, match="Following phases are not in database: Unobtainium"):
            model.generate_phreeqc_script()

    def test_dict_input_warns(self):
        with pytest.warns(DeprecationWarning, match="Solutions: dict input is deprecated"):
            solutions = Solutions({"Ca": [1e-3], "Cl": [2e-3]})
        assert solutions.block_numbers is None

    @pytest.mark.parametrize("settings, options", [
        (pd.DataFrame({"block": [1], "temp": [10.0]}), {}),
        (None, {"temp": 10.0}),
    ])
    def test_dict_input_rejects_settings_and_options(self, settings, options):
        with pytest.raises(TypeError, match="settings and options require a components DataFrame"):
            Solutions({"Ca": [1e-3]}, settings, **options)

    @pytest.mark.parametrize("value, given", [
        (None, False), (np.nan, False), (0.0, True), ("", True), ([1, 2], True),
    ])
    def test_is_given(self, value, given):
        """A cell is given unless it is None or NaN; list-like cells count as given."""
        assert tables.is_given(value) is given

    def test_components_must_be_dataframe(self):
        with pytest.raises(TypeError, match="Solutions components must be a pandas DataFrame, got list"):
            Solutions([["Ca", 1e-3]])


# ==================== EquilibriumPhases ====================

class TestEquilibriumPhasesTable:

    def test_defaults_and_options(self, tmp_path):
        components, settings = tut01_solution_tables()
        eq = pd.DataFrame({
            "block": [5, 5, 5],
            "phase": ["Calcite", "Dolomite", "CO2(g)"],
            "si": [np.nan, 0.0, -3.5],
            "m0": [1e-3, 0.0, np.nan],
            "alternative": [np.nan, "Calcite", np.nan],
            "constraint": [np.nan, "precipitate_only", np.nan],
            "force_equality": [np.nan, True, np.nan],
        })
        eq_settings = pd.DataFrame({"block": [5], "note": ["aquifer"]})
        eq_phases = EquilibriumPhases(eq, eq_settings, ic=5)
        model = build_model(tmp_path, Solutions(components, settings, ic=1), eq_phases)
        model.initialize()

        script = open(model.phinp).read()
        assert script_blocks(script, "EQUILIBRIUM_PHASES") == {
            "EQUILIBRIUM_PHASES 5 aquifer": [
                "Calcite 0.00000e+00 1.00000e-03",
                "Dolomite 0.00000e+00 Calcite 0.00000e+00 precipitate_only",
                "-force_equality true",
                "CO2(g) -3.50000e+00 1.00000e+01",
            ]
        }

    def test_block_numbers_kept_after_set(self, tmp_path):
        components, settings = tut01_solution_tables()
        eq = tut01_eq_table()
        eq = pd.concat([eq, eq.assign(block=7, m0=[0.0, 0.0])], ignore_index=True)
        eq["block"] = eq["block"].replace({1: 3})
        eq_phases = EquilibriumPhases(eq, ic=np.array([[[3, 3, 7, 7]]]))
        model = build_model(tmp_path, Solutions(components, settings, ic=1), eq_phases)
        assert list(model.equilibrium_phases.data) == [0, 1]
        assert model.equilibrium_phases.block_numbers == [3, 7]

        model.initialize()
        headers = list(script_blocks(open(model.phinp).read(), "EQUILIBRIUM_PHASES"))
        assert headers == ["EQUILIBRIUM_PHASES 3", "EQUILIBRIUM_PHASES 7"]

        m0 = utils.map_species_property_to_grid(
            model.equilibrium_phases.data, model.equilibrium_phases.ic, "Calcite", "m0",
            block_numbers=model.equilibrium_phases.block_numbers)
        np.testing.assert_allclose(m0[0, 0], [1.220625e-4, 1.220625e-4, 0.0, 0.0])

    @pytest.mark.parametrize("change, match", [
        ({"sat_index": [0.0, 0.0]}, "Unknown column"),
        ({"phase": ["Calcite", "Calcite"]}, "more than once"),
        ({"constraint": ["dissolve", np.nan]}, "'constraint' must be one of"),
        ({"force_equality": ["maybe", np.nan]}, "must be True or False"),
        ({"m0": ["lots", 0.0]}, "'m0' for Calcite in EQUILIBRIUM_PHASES 1 must be a number"),
        ({"phase": ["Calcite", np.nan]}, "Empty 'phase'"),
    ])
    def test_invalid_components(self, change, match):
        with pytest.raises(ValueError, match=match):
            EquilibriumPhases(tut01_eq_table().assign(**change))

    def test_missing_required_column(self):
        with pytest.raises(ValueError, match=r"Missing required column\(s\) \['phase'\]"):
            EquilibriumPhases(tut01_eq_table().drop(columns="phase"))

    def test_empty_tables_raise(self):
        with pytest.raises(ValueError, match="define no blocks"):
            EquilibriumPhases(tut01_eq_table().iloc[0:0])

    def test_settings_only_block_warns(self, tmp_path):
        eq_settings = pd.DataFrame({"block": [1, 4], "note": ["sand", "clay"]})
        with pytest.warns(UserWarning, match=r"EquilibriumPhases block\(s\) \[4\] .* with every phase at m0 = 0"):
            eq_phases = EquilibriumPhases(tut01_eq_table(), eq_settings, ic=1)
        assert eq_phases.block_numbers == [1, 4]
        components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, settings, ic=1), eq_phases)
        blocks = script_blocks(model.generate_phreeqc_script(), "EQUILIBRIUM_PHASES")
        assert sorted(blocks["EQUILIBRIUM_PHASES 4 clay"]) == [
            "Calcite 0.00000e+00 0.00000e+00", "Dolomite 0.00000e+00 0.00000e+00"]

    def test_empty_si_and_m0_warn(self):
        eq = tut01_eq_table().assign(si=[np.nan, 0.0], m0=[1.0, np.nan])
        with pytest.warns(UserWarning, match=r"empty cells use the PHREEQC defaults: "
                                             r"si = 0.0 for Calcite in EQUILIBRIUM_PHASES 1; "
                                             r"m0 = 10.0 for Dolomite in EQUILIBRIUM_PHASES 1$"):
            eq_phases = EquilibriumPhases(eq)
        assert eq_phases.data[0]["Calcite"] == {"si": 0.0, "m0": 1.0}
        assert eq_phases.data[0]["Dolomite"] == {"si": 0.0, "m0": 10.0}

    @pytest.mark.parametrize("cls, table", [
        (Solutions, lambda: tut01_solution_tables()[0]),
        (EquilibriumPhases, tut01_eq_table),
    ])
    def test_ic_type_checked(self, cls, table):
        with pytest.raises(AssertionError, match="ic must be an int, float or ndarray"):
            cls(table(), ic=[1, 1, 2])

    def test_note_stored_in_settings(self):
        eq_phases = EquilibriumPhases(tut01_eq_table(), pd.DataFrame({"block": [1], "note": ["two\nlines"]}))
        assert eq_phases.settings == {1: {"note": "two lines"}}

    def test_externalio_keeps_each_block(self, tmp_path):
        components, settings = tut01_solution_tables()
        eq = tut01_eq_table()
        eq = pd.concat([eq, eq.assign(block=2, si=[-0.5, 0.0], m0=[2e-4, 0.0],
                                      constraint=[np.nan, "precipitate_only"],
                                      force_equality=[True, np.nan])], ignore_index=True)
        model = build_model(tmp_path, Solutions(components, settings, ic=1),
                            EquilibriumPhases(eq, ic=np.array([[[1, 1, 2, 2]]])))
        model.config.reactive["externalio"] = True
        model.initialize()
        # edit the layer file: cell 4 gets more Calcite
        path = os.path.join(model.wd, "equilibrium_phases.Calcite.m0.layer1.txt")
        values = np.loadtxt(path)
        values[3] = 5e-3
        values[2] = 2.0000123456789012e-4  # e.g. a value calibrated by PEST
        np.savetxt(path, values, fmt="%.17e")
        reg, script = regenerate(model)
        # the config holds only the names; si comes from each cell's block in phinp.dat
        assert set(reg.config["equilibrium_phases"]) == {"names", "m0"}
        blocks = script_blocks(script, "EQUILIBRIUM_PHASES")
        assert blocks["EQUILIBRIUM_PHASES 1"] == ["Calcite 0.00000e+00 0.0001220625",
                                                  "Dolomite 0.00000e+00 0.0"]
        # m0 is written at full precision
        assert blocks["EQUILIBRIUM_PHASES 3"] == ["Calcite -5.00000e-01 0.00020000123456789012",
                                                  "-force_equality true",
                                                  "Dolomite 0.00000e+00 0.0 precipitate_only"]
        assert blocks["EQUILIBRIUM_PHASES 4"][0] == "Calcite -5.00000e-01 0.005"
        phreeqc_accepts(script)

    def test_externalio_no_si_warning_when_equal(self, tmp_path):
        components, settings = tut01_solution_tables()
        eq = tut01_eq_table()
        eq = pd.concat([eq, eq.assign(block=2)], ignore_index=True)
        model = build_model(tmp_path, Solutions(components, settings, ic=1),
                            EquilibriumPhases(eq, ic=np.array([[[1, 1, 2, 2]]])))
        model.config.reactive["externalio"] = True
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            model.initialize()

    def test_dict_input_warns(self):
        with pytest.warns(DeprecationWarning, match="EquilibriumPhases: dict input is deprecated"):
            eq_phases = EquilibriumPhases({1: {"Calcite": {"si": 0.0, "m0": 1.0}}})
        assert eq_phases.block_numbers is None

    def test_missing_ic_raises(self, tmp_path):
        components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        with pytest.raises(ValueError, match="EquilibriumPhases has no ic"):
            model.set_equilibrium_phases(EquilibriumPhases(tut01_eq_table()))
        assert model.equilibrium_phases is None

        eq_phases = EquilibriumPhases(tut01_eq_table())
        eq_phases.set_ic(1)
        model.set_equilibrium_phases(eq_phases)
        assert model.equilibrium_phases.ic.shape == model.grid_shape

    def test_dict_input_rejects_settings(self):
        with pytest.raises(TypeError, match="settings requires a components DataFrame"):
            EquilibriumPhases({1: {"Calcite": {"si": 0.0, "m0": 1.0}}},
                              pd.DataFrame({"block": [1], "note": ["sand"]}))


# ==================== Other blocks with table solutions ====================

class TestEquilibrateWithTableSolutions:

    def numbered_solutions(self):
        components, settings = tut01_solution_tables()
        components["block"] = components["block"].replace({1: 10, 2: 20})
        settings["block"] = settings["block"].replace({1: 10, 2: 20})
        return Solutions(components, settings)

    def test_surface_defaults_to_first_block(self, tmp_path):
        surfaces = SurfacePhases({0: {"Hfo_w": [0.001, 600, 1]}})
        surfaces.set_ic(1)
        model = build_model(tmp_path, self.numbered_solutions())
        model.set_phases(surfaces)
        model.initialize()
        block = script_blocks(open(model.phinp).read(), "SURFACE")["SURFACE 1"]
        assert "-equilibrate 10" in block

    def test_surface_undefined_solution_raises(self, tmp_path):
        surfaces = SurfacePhases({0: {"Hfo_w": [0.001, 600, 1]}})
        surfaces.set_ic(1)
        surfaces.set_equilibrate_solutions([1])
        model = build_model(tmp_path, self.numbered_solutions())
        model.set_phases(surfaces)
        with pytest.raises(ValueError, match=r"undefined solution 1; defined solutions are \[10, 20\]"):
            model.initialize()

    def test_exchange_undefined_solution_raises(self, tmp_path):
        exchanger = ExchangePhases({0: {"X": {"m0": 0.001}}})
        exchanger.set_ic(1)
        exchanger.set_equilibrate_solutions([1])
        model = build_model(tmp_path, self.numbered_solutions())
        model.set_exchange_phases(exchanger)
        with pytest.raises(ValueError, match=r"undefined solution 1; defined solutions are \[10, 20\]"):
            model.initialize()


# ==================== ExchangePhases ====================

def numbered_solutions():
    """tut01 solutions numbered 10 and 20 instead of 1 and 2."""
    components, settings = tut01_solution_tables()
    components["block"] = components["block"].replace({1: 10, 2: 20})
    settings["block"] = settings["block"].replace({1: 10, 2: 20})
    return Solutions(components, settings)


def exchange_table():
    return pd.DataFrame({
        "block": [3, 3, 7],
        "exchanger": ["X", "NaX", "CaX2"],
        "m0": [0.087, 0.0035, 0.04],
    })


class TestExchangePhasesTable:

    def test_blocks_and_default_equilibrate(self, tmp_path):
        exchanger = ExchangePhases(exchange_table(), pd.DataFrame({"block": [7], "note": ["clay"]}),
                                   ic=np.array([[[3, 3, 7, 7]]]))
        assert exchanger.block_numbers == [3, 7]
        assert exchanger.data == {0: {"X": {"m0": 0.087}, "NaX": {"m0": 0.0035}},
                                  1: {"CaX2": {"m0": 0.04}}}
        model = build_model(tmp_path, numbered_solutions())
        model.set_exchange_phases(exchanger)
        model.initialize()
        assert script_blocks(open(model.phinp).read(), "EXCHANGE") == {
            "EXCHANGE 3": ["-equilibrate 10", "X 8.70000e-02", "NaX 3.50000e-03"],
            "EXCHANGE 7 clay": ["-equilibrate 10", "CaX2 4.00000e-02"],
        }

    def test_equilibrate_settings_option_and_none(self, tmp_path):
        settings = pd.DataFrame({"block": [3, 7], "equilibrate": [20, "none"],
                                 "pitzer_exchange_gammas": [np.nan, False]})
        exchanger = ExchangePhases(exchange_table(), settings, ic=3, equilibrate=10)
        model = build_model(tmp_path, numbered_solutions())
        model.set_exchange_phases(exchanger)
        blocks = script_blocks(model.generate_phreeqc_script(), "EXCHANGE")
        assert blocks["EXCHANGE 3"][0] == "-equilibrate 20"
        assert blocks["EXCHANGE 7"] == ["-pitzer_exchange_gammas false", "CaX2 4.00000e-02"]

    def test_related_to_phase(self, tmp_path):
        components = pd.DataFrame({"block": [1], "exchanger": ["X"], "phase": ["Goethite"],
                                   "phase_type": ["equilibrium_phase"], "per_mole": [0.3]})
        exchanger = ExchangePhases(components, ic=1)
        assert exchanger.data == {0: {}}
        eq = EquilibriumPhases(pd.DataFrame({"block": [1], "phase": ["Goethite"], "si": [0.0],
                                             "m0": [0.01]}), ic=1)
        components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, settings, ic=1), eq)
        model.set_exchange_phases(exchanger)
        model.initialize()
        assert script_blocks(open(model.phinp).read(), "EXCHANGE") == {
            "EXCHANGE 1": ["-equilibrate 1", "X Goethite equilibrium_phase 3.00000e-01"]}

    @pytest.mark.parametrize("eq_table, kinetics, match", [
        (None, None, r"X in EXCHANGE 1 is related to Goethite, but EQUILIBRIUM_PHASES 1 is not "
                     "defined"),
        (pd.DataFrame({"block": [2], "phase": ["Goethite"], "si": [0.0], "m0": [0.01]}), None,
         "but EQUILIBRIUM_PHASES 1 is not defined"),
        (pd.DataFrame({"block": [1], "phase": ["Calcite"], "si": [0.0], "m0": [0.01]}), None,
         "X in EXCHANGE 1 is related to Goethite, which is not in EQUILIBRIUM_PHASES 1"),
        (None, pd.DataFrame({"block": [1], "rate": ["Calcite"], "m0": [1e-3]}),
         "related to Goethite, which is not in KINETICS 1"),
    ])
    def test_related_phase_block_missing_raises(self, tmp_path, eq_table, kinetics, match):
        phase_type = "equilibrium_phase" if kinetics is None else "kinetic_reactant"
        components = pd.DataFrame({"block": [1], "exchanger": ["X"], "phase": ["Goethite"],
                                   "phase_type": [phase_type], "per_mole": [0.3]})
        eq = None if eq_table is None else EquilibriumPhases(eq_table, ic=int(eq_table["block"][0]))
        sol_components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(sol_components, settings, ic=1), eq)
        model.set_exchange_phases(ExchangePhases(components, ic=1))
        if kinetics is not None:
            model.set_phases(KineticPhases(kinetics, ic=1))
        with pytest.raises(ValueError, match=match):
            model.generate_phreeqc_script()

    def test_related_phase_ic_mismatch_raises(self, tmp_path):
        components = pd.DataFrame({"block": [3], "exchanger": ["X"], "phase": ["Goethite"],
                                   "phase_type": ["equilibrium_phase"], "per_mole": [0.3]})
        eq = EquilibriumPhases(pd.DataFrame({"block": [1, 3], "phase": ["Goethite", "Goethite"],
                                             "si": [0.0, 0.0], "m0": [0.1, 0.01]}),
                               ic=np.array([[[3, 3, 1, 1]]]))
        sol_components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(sol_components, settings, ic=1), eq)
        model.set_exchange_phases(ExchangePhases(components, ic=3))
        with pytest.raises(ValueError, match=r"X in EXCHANGE 3 is related to Goethite, so its sites "
                                             r"are set from EQUILIBRIUM_PHASES 3, but cells with "
                                             r"EXCHANGE 3 have EquilibriumPhases ic \[1\]; give "
                                             "these cells EquilibriumPhases ic 3"):
            model.initialize()

    @pytest.mark.parametrize("change, match", [
        ({"m0": [np.nan, 0.0035, 0.04]}, r"X in EXCHANGE 3: give 'm0', or 'phase'"),
        ({"phase": ["Goethite", np.nan, np.nan]}, r"give either \['m0'\] or 'phase'"),
        ({"m0": [np.nan, 0.0035, 0.04], "phase": ["Goethite", np.nan, np.nan]},
         r"related to a phase needs \['phase_type', 'per_mole'\]"),
        ({"m0": [np.nan, 0.0035, 0.04], "phase": ["Goethite", np.nan, np.nan],
          "phase_type": ["mineral", np.nan, np.nan], "per_mole": [0.3, np.nan, np.nan]},
         "'phase_type' must be one of"),
        ({"exchanger": ["X", "X", "CaX2"]}, "X appears more than once in EXCHANGE 3"),
        ({"cec": [1, 1, 1]}, "Unknown column"),
    ])
    def test_invalid_components(self, change, match):
        with pytest.raises(ValueError, match=match):
            ExchangePhases(exchange_table().assign(**change))

    @pytest.mark.parametrize("settings, options, match", [
        (pd.DataFrame({"block": [3], "equilibrate": ["soln"]}), {},
         "'equilibrate' for block 3 in ExchangePhases settings must be a solution number or 'none'"),
        (None, {"equilibrate": 1.5}, "ExchangePhases option 'equilibrate' must be a solution number"),
    ])
    def test_invalid_equilibrate(self, settings, options, match):
        with pytest.raises(ValueError, match=match):
            ExchangePhases(exchange_table(), settings, **options)

    @pytest.mark.parametrize("components", [
        pd.DataFrame({"block": [3], "exchanger": ["X"], "m0": [0.087]}),
        pd.DataFrame({"block": [3], "exchanger": ["X"], "phase": ["Goethite"],
                      "phase_type": ["equilibrium_phase"], "per_mole": [0.3]}),
    ])
    def test_site_without_equilibrate_raises(self, tmp_path, components):
        eq = EquilibriumPhases(pd.DataFrame({"block": [3], "phase": ["Goethite"], "si": [0.0],
                                             "m0": [0.01]}), ic=3)
        model = build_model(tmp_path, numbered_solutions(), eq)
        model.set_exchange_phases(ExchangePhases(components, ic=3, equilibrate="none"))
        with pytest.raises(ValueError, match=r"EXCHANGE 3 has equilibrate 'none' but lists the "
                                             r"exchange site\(s\) \['X'\].*e.g. NaX or CaX2"):
            model.generate_phreeqc_script()

    def test_empty_equilibrate_cell_means_none(self, tmp_path):
        # pd.read_csv reads None and NA as empty cells, which mean "none"
        csv = io.StringIO("block,note,equilibrate\n3,sand,None\n7,clay,NA\n")
        exchanger = ExchangePhases(exchange_table().assign(exchanger=["NaX", "KX", "CaX2"]),
                                   pd.read_csv(csv), ic=3, equilibrate=20)
        model = build_model(tmp_path, numbered_solutions())
        model.set_exchange_phases(exchanger)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            blocks = script_blocks(model.generate_phreeqc_script(), "EXCHANGE")
        assert blocks == {"EXCHANGE 3 sand": ["NaX 8.70000e-02", "KX 3.50000e-03"],
                          "EXCHANGE 7 clay": ["CaX2 4.00000e-02"]}

    def test_empty_equilibrate_cell_with_site_raises(self, tmp_path):
        settings = pd.DataFrame({"block": [3, 7], "equilibrate": [np.nan, 10]})
        model = build_model(tmp_path, numbered_solutions())
        model.set_exchange_phases(ExchangePhases(exchange_table(), settings, ic=3))
        with pytest.raises(ValueError, match=r"EXCHANGE 3 has equilibrate 'none' but lists the "
                                             r"exchange site\(s\) \['X'\]"):
            model.generate_phreeqc_script()

    @pytest.mark.parametrize("settings, options, match", [
        (None, {}, "EXCHANGE 3, 7 equilibrate with solution 10 (the first solution, by default)"),
        (pd.DataFrame({"block": [3], "equilibrate": [10]}), {},
         "EXCHANGE 7 equilibrates with solution 10 (the first solution, by default)"),
        (pd.DataFrame({"block": [3], "note": ["sand"]}), {"equilibrate": 20},
         "EXCHANGE 3, 7 equilibrate with solution 20 (from the 'equilibrate' option)"),
        (None, {"equilibrate": "none"},
         "EXCHANGE 3, 7 are not equilibrated (from the 'equilibrate' option)"),
    ])
    def test_equilibrate_not_in_settings_warns(self, tmp_path, settings, options, match):
        exchanger = ExchangePhases(exchange_table().assign(exchanger=["NaX", "KX", "CaX2"]),
                                   settings, ic=3, **options)
        model = build_model(tmp_path, numbered_solutions())
        model.set_exchange_phases(exchanger)
        with pytest.warns(UserWarning, match=re.escape(match) + ".*give 'equilibrate' in the "
                                                                "settings table"):
            model.generate_phreeqc_script()

    def test_dict_input_defaults_to_first_solution(self, tmp_path):
        with pytest.warns(DeprecationWarning):
            exchanger = ExchangePhases({0: {"X": {"m0": 0.087}}})
        exchanger.ic = 1
        components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        model.set_exchange_phases(exchanger)
        with pytest.warns(UserWarning, match=r"EXCHANGE 1 equilibrates with solution 1 \(the first "
                                             r"solution, by default\); call "
                                             r"set_equilibrate_solutions\(\)"):
            script = model.generate_phreeqc_script()
        assert "-equilibrate 1" in script_blocks(script, "EXCHANGE")["EXCHANGE 1"]

    def test_undefined_equilibrate_solution_raises(self, tmp_path):
        model = build_model(tmp_path, numbered_solutions())
        model.set_exchange_phases(ExchangePhases(exchange_table(), ic=3, equilibrate=1))
        with pytest.raises(ValueError, match=r"EXCHANGE 3 equilibrates with undefined solution 1; "
                                             r"defined solutions are \[10, 20\]"):
            model.generate_phreeqc_script()

    def test_set_equilibrate_solutions_rejected(self):
        with pytest.raises(TypeError, match="takes 'equilibrate' in the settings table"):
            ExchangePhases(exchange_table()).set_equilibrate_solutions([1, 1])

    def test_missing_ic_raises(self, tmp_path):
        model = build_model(tmp_path, numbered_solutions())
        with pytest.raises(ValueError, match="ExchangePhases has no ic"):
            model.set_exchange_phases(ExchangePhases(exchange_table()))

    def test_ic_undefined_block_raises(self, tmp_path):
        model = build_model(tmp_path, numbered_solutions())
        model.set_exchange_phases(ExchangePhases(exchange_table(), ic=5))
        with pytest.raises(ValueError, match=r"ExchangePhases ic refers to undefined block\(s\) \[5\]"):
            model.initialize()

    def test_externalio_keeps_each_block(self, tmp_path):
        # same exchangers in every block: the externalio layer files need each one in each block
        components = pd.DataFrame({"block": [3, 7], "exchanger": ["NaX", "NaX"], "m0": [0.087, 0.1]})
        settings = pd.DataFrame({"block": [3, 7], "equilibrate": [10, 20],
                                 "pitzer_exchange_gammas": [np.nan, False]})
        model = build_model(tmp_path, numbered_solutions())
        model.set_exchange_phases(ExchangePhases(components, settings, ic=np.array([[[3, 3, 7, 7]]])))
        model.config.reactive["externalio"] = True
        model.initialize()
        _, script = regenerate(model)
        blocks = script_blocks(script, "EXCHANGE")
        assert blocks["EXCHANGE 2"] == ["-equilibrate 10", "NaX 0.087"]
        assert blocks["EXCHANGE 3"] == ["-equilibrate 20", "-pitzer_exchange_gammas false",
                                        "NaX 0.1"]
        phreeqc_accepts(script)

    def test_externalio_keeps_related_exchanger(self, tmp_path):
        components = pd.DataFrame({"block": [1, 1], "exchanger": ["NaX", "X"],
                                   "m0": [0.01, np.nan], "phase": [np.nan, "Goethite"],
                                   "phase_type": [np.nan, "equilibrium_phase"],
                                   "per_mole": [np.nan, 0.3]})
        eq = EquilibriumPhases(pd.DataFrame({"block": [1], "phase": ["Goethite"], "si": [0.0],
                                             "m0": [0.01]}), ic=1)
        sol_components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(sol_components, settings, ic=1), eq)
        model.set_exchange_phases(ExchangePhases(components, ic=1))
        model.config.reactive["externalio"] = True
        model.initialize()
        _, script = regenerate(model)
        assert script_blocks(script, "EXCHANGE")["EXCHANGE 4"] == [
            "-equilibrate 1", "NaX 0.01", "X Goethite equilibrium_phase 3.00000e-01"]
        # each cell's EXCHANGE is related to the EQUILIBRIUM_PHASES of the same cell,
        # written before it
        assert script.index("EQUILIBRIUM_PHASES 4") < script.index("EXCHANGE 4")
        phreeqc_accepts(script)

    def test_dict_input_warns_and_rejects_settings(self):
        with pytest.warns(DeprecationWarning, match="ExchangePhases: dict input is deprecated"):
            exchanger = ExchangePhases({0: {"X": {"m0": 0.1}}})
        assert exchanger.block_numbers is None
        with pytest.raises(TypeError, match="settings and options require a components DataFrame"):
            ExchangePhases({0: {"X": {"m0": 0.1}}}, equilibrate=1)


# ==================== KineticPhases ====================

def kinetic_table():
    return pd.DataFrame({
        "block": [2, 5],
        "rate": ["Calcite", "Calcite"],
        "m0": [1e-3, 2e-3],
        "parm1": [1.0, 1.0],
        "parm2": [0.6, 0.6],
    })


class TestKineticPhasesTable:

    def test_blocks_parms_and_options(self, tmp_path):
        table = kinetic_table().assign(formula=["CaCO3   1", np.nan], tol=[1e-8, np.nan])
        settings = pd.DataFrame({"block": [5], "note": ["sand"], "step_divide": [100]})
        kinetics = KineticPhases(table, settings, ic=np.array([[[2, 2, 5, 5]]]), step_divide=10)
        assert kinetics.block_numbers == [2, 5]
        components, sol_settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, sol_settings, ic=1))
        model.set_phases(kinetics)
        model.initialize()
        assert script_blocks(open(model.phinp).read(), "KINETICS") == {
            "KINETICS 2": ["Calcite", "-m0 1.00000e-03", "-parms 1.00000e+00 6.00000e-01",
                           "-formula CaCO3 1", "-tol 1.00000e-08", "-step_divide 10.0"],
            "KINETICS 5 sand": ["Calcite", "-m0 2.00000e-03", "-parms 1.00000e+00 6.00000e-01",
                                "-step_divide 100.0"],
        }

    def test_integration_options(self, tmp_path):
        settings = pd.DataFrame({"block": [2, 5], "runge_kutta": [6, np.nan],
                                 "cvode": [np.nan, True], "cvode_steps": [np.nan, 200],
                                 "cvode_order": [np.nan, 3]})
        kinetics = KineticPhases(kinetic_table(), settings, ic=np.array([[[2, 2, 5, 5]]]),
                                 step_divide=10, bad_step_max=500)
        components, sol_settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, sol_settings, ic=1))
        model.set_phases(kinetics)
        model.initialize()
        blocks = script_blocks(open(model.phinp).read(), "KINETICS")
        assert blocks["KINETICS 2"][3:] == ["-step_divide 10.0", "-runge_kutta 6", "-bad_step_max 500"]
        assert blocks["KINETICS 5"][3:] == ["-step_divide 10.0", "-bad_step_max 500", "-cvode true",
                                            "-cvode_steps 200", "-cvode_order 3"]

    @pytest.mark.parametrize("settings, options, match", [
        ({"runge_kutta": [4, np.nan]}, {}, r"KINETICS 2: 'runge_kutta' must be one of \[1, 2, 3, 6\], got 4"),
        ({"cvode_order": [9, np.nan], "cvode": [True, np.nan]}, {}, "'cvode_order' must be one of"),
        ({"bad_step_max": [2.5, np.nan]}, {}, "'bad_step_max' must be a positive integer, got 2.5"),
        ({"cvode_steps": [100, np.nan]}, {}, r"KINETICS 2: \['cvode_steps'\] need 'cvode' = True"),
        (None, {"step_divide": -1}, "KineticPhases options: 'step_divide' must be positive"),
        (None, {"cvode": "maybe"}, "Column 'cvode' must be True or False"),
    ])
    def test_invalid_integration_options(self, settings, options, match):
        if settings is not None:
            settings = pd.DataFrame({"block": [2, 5], **settings})
        with pytest.raises(ValueError, match=match):
            KineticPhases(kinetic_table(), settings, **options)

    @pytest.mark.parametrize("settings, options", [
        (pd.DataFrame({"block": [2], "steps": [3600]}), {}),
        (None, {"steps": 60}),
    ])
    def test_steps_rejected(self, settings, options):
        with pytest.raises(ValueError, match="'steps' is not supported: KINETICS -steps has no "
                                             "effect in mf6rtm"):
            KineticPhases(kinetic_table(), settings, **options)

    def test_dict_steps_warns(self):
        data = {0: {"Calcite": {"m0": 1.0, "parms": [1.0, 0.6], "steps": 3600}}}
        with pytest.warns(UserWarning, match=r"'steps' given for \['Calcite'\]: KINETICS -steps "
                                             "has no effect"):
            KineticPhases(data)

    def test_padding_keeps_parameters(self):
        table = pd.DataFrame({"block": [1, 2], "rate": ["Calcite", "Orgc_sed"], "m0": [1.0, 10.0],
                              "parm1": [1.0, 9.5e-10], "parm2": [0.6, np.nan],
                              "formula": [np.nan, "Orgc_sed -1.0 C 1.0"]})
        kinetics = KineticPhases(table)
        assert kinetics.data[0]["Orgc_sed"] == {"m0": 0.0, "parms": [9.5e-10],
                                                "formula": "Orgc_sed -1.0 C 1.0"}
        assert kinetics.data[1]["Calcite"] == {"m0": 0.0, "parms": [1.0, 0.6]}

    @pytest.mark.parametrize("change, match", [
        ({"m0": [np.nan, 1.0]}, "Empty 'm0' for Calcite in KINETICS 2"),
        ({"parm1": [np.nan, 1.0]}, "Calcite in KINETICS 2: parm columns must be filled from parm1"),
        ({"parm3": [1.0, 1.0], "parm2": [0.6, 0.6]}, None),
        ({"rate": ["Calcite", np.nan]}, "Empty 'rate'"),
        ({"m0": ["lots", 1.0]}, "'m0' for Calcite in KINETICS 2 must be a number"),
    ])
    def test_invalid_components(self, change, match):
        if match is None:
            KineticPhases(kinetic_table().assign(**change))
            return
        with pytest.raises(ValueError, match=match):
            KineticPhases(kinetic_table().assign(**change))

    def test_parm_columns_without_gaps(self):
        with pytest.raises(ValueError, match=r"parm1, parm2, \.\.\. without gaps, got \['parm1', 'parm3'\]"):
            KineticPhases(kinetic_table().drop(columns="parm2").assign(parm3=[1.0, 1.0]))

    def test_missing_ic_raises(self, tmp_path):
        components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        with pytest.raises(ValueError, match=r"KineticPhases has no ic: .* before set_phases\(\)"):
            model.set_phases(KineticPhases(kinetic_table()))

    def test_externalio_keeps_each_block(self, tmp_path):
        table = kinetic_table().assign(parm1=[1.0, 2.0], tol=[1e-8, np.nan])
        settings = pd.DataFrame({"block": [5], "cvode": [True]})
        components, sol_settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, sol_settings, ic=1))
        model.set_phases(KineticPhases(table, settings, ic=np.array([[[2, 2, 5, 5]]]),
                                       step_divide=10))
        model.config.reactive["externalio"] = True
        model.initialize()
        path = os.path.join(model.wd, "kinetic_phases.Calcite.m0.layer1.txt")
        values = np.loadtxt(path)
        values[0] = 3e-3
        np.savetxt(path, values)
        _, script = regenerate(model)
        blocks = script_blocks(script, "KINETICS")
        assert blocks["KINETICS 1"] == ["Calcite", "-m0 0.003", "-parms 1.00000e+00 6.00000e-01",
                                        "-tol 1.00000e-08", "-step_divide 10.0"]
        assert blocks["KINETICS 4"] == ["Calcite", "-m0 0.002", "-parms 2.00000e+00 6.00000e-01",
                                        "-step_divide 10.0", "-cvode true"]
        phreeqc_accepts(script)

    def test_dict_input_warns(self):
        with pytest.warns(DeprecationWarning, match="KineticPhases: dict input is deprecated"):
            kinetics = KineticPhases({1: {"Calcite": {"m0": 1.0, "parms": [1.0]}}})
        assert kinetics.block_numbers is None

    def test_parse_kinetics_dataframe_deprecated(self):
        old = pd.DataFrame({"phase": ["Calcite"], "m0": [4.0], "parm1": [100.0], "num": [1]})
        with pytest.warns(DeprecationWarning, match="parse_kinetics_dataframe is deprecated"):
            utils.parse_kinetics_dataframe(old)


# ==================== SurfacePhases ====================

def surface_table():
    return pd.DataFrame({
        "block": [4, 4],
        "surface": ["Hfo_w", "Hfo_s"],
        "sites": [2e-3, 5e-5],
        "area": [600.0, np.nan],
        "mass": [1.0, np.nan],
    })


class TestSurfacePhasesTable:

    def test_direct_lines_and_options(self, tmp_path):
        settings = pd.DataFrame({"block": [4], "note": ["hfo"], "sites_units": ["absolute"]})
        surfaces = SurfacePhases(surface_table(), settings, ic=4, no_edl=True)
        model = build_model(tmp_path, numbered_solutions())
        model.set_phases(surfaces)
        model.initialize()
        assert script_blocks(open(model.phinp).read(), "SURFACE") == {
            "SURFACE 4 hfo": ["-equilibrate 10", "-sites_units absolute", "-no_edl",
                              "Hfo_w 2.00000e-03 6.00000e+02 1.00000e+00", "Hfo_s 5.00000e-05"]}

    def test_equilibrate_empty_cell_and_default(self, tmp_path):
        table = pd.concat([surface_table(), surface_table().assign(block=5)], ignore_index=True)
        csv = io.StringIO("block,note,equilibrate\n4,hfo,None\n")
        model = build_model(tmp_path, numbered_solutions())
        model.set_phases(SurfacePhases(table, pd.read_csv(csv), ic=4))
        with pytest.warns(UserWarning, match=r"SURFACE 5 equilibrates with solution 10 \(the "
                                             r"first solution, by default\)") as record:
            blocks = script_blocks(model.generate_phreeqc_script(), "SURFACE")
        assert not any("SURFACE 4" in str(w.message) for w in record)
        assert blocks["SURFACE 4 hfo"][0] == "Hfo_w 2.00000e-03 6.00000e+02 1.00000e+00"
        assert blocks["SURFACE 5"][0] == "-equilibrate 10"

    def test_dict_input_default_warns(self, tmp_path):
        with pytest.warns(DeprecationWarning):
            surfaces = SurfacePhases({0: {"Hfo_w": [2e-3, 600.0, 1.0]}})
        surfaces.ic = 1
        components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        model.set_phases(surfaces)
        with pytest.warns(UserWarning, match=r"SURFACE 1 equilibrates with solution 1 .*call "
                                             r"set_equilibrate_solutions\(\)"):
            model.generate_phreeqc_script()

    def test_related_to_phase(self, tmp_path):
        components = pd.DataFrame({"block": [1], "surface": ["Hfo_w"], "phase": ["Goethite"],
                                   "phase_type": ["equilibrium_phase"], "per_mole": [0.2],
                                   "area_per_mole": [600.0]})
        eq = EquilibriumPhases(pd.DataFrame({"block": [1], "phase": ["Goethite"], "si": [0.0],
                                             "m0": [0.01]}), ic=1)
        sol_components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(sol_components, settings, ic=1), eq)
        model.set_phases(SurfacePhases(components, ic=1, equilibrate=2))
        model.initialize()
        assert script_blocks(open(model.phinp).read(), "SURFACE") == {
            "SURFACE 1": ["-equilibrate 2",
                          "Hfo_w Goethite equilibrium_phase 2.00000e-01 6.00000e+02"]}

    def test_externalio_related_surface_per_cell(self, tmp_path):
        # a surface related to a phase needs the EQUILIBRIUM_PHASES of the same number before it
        components = pd.DataFrame({"block": [1], "surface": ["Hfo_w"], "phase": ["Goethite"],
                                   "phase_type": ["equilibrium_phase"], "per_mole": [0.2],
                                   "area_per_mole": [600.0]})
        eq = EquilibriumPhases(pd.DataFrame({"block": [1], "phase": ["Goethite"], "si": [0.0],
                                             "m0": [0.01]}), ic=1)
        sol_components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(sol_components, settings, ic=1), eq)
        model.set_phases(SurfacePhases(components, ic=1, equilibrate=2))
        model.config.reactive["externalio"] = True
        model.initialize()
        reg, script = regenerate(model)
        assert script_blocks(script, "SURFACE")["SURFACE 3"] == [
            "-equilibrate 2", "Hfo_w Goethite equilibrium_phase 2.00000e-01 6.00000e+02"]
        assert script.index("EQUILIBRIUM_PHASES 3") < script.index("SURFACE 3")
        assert reg.regenerated_keywords == ["EQUILIBRIUM_PHASES", "SURFACE"]
        phreeqc_accepts(script)

    def test_related_phase_checks(self, tmp_path):
        components = pd.DataFrame({"block": [1], "surface": ["Hfo_w"], "phase": ["Goethite"],
                                   "phase_type": ["equilibrium_phase"], "per_mole": [0.2],
                                   "area_per_mole": [600.0]})
        sol_components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(sol_components, settings, ic=1))
        model.set_phases(SurfacePhases(components, ic=1))
        with pytest.raises(ValueError, match="Hfo_w in SURFACE 1 is related to Goethite, but "
                                             "EQUILIBRIUM_PHASES 1 is not defined"):
            model.generate_phreeqc_script()
        eq = EquilibriumPhases(pd.DataFrame({"block": [1, 2], "phase": ["Goethite", "Goethite"],
                                             "si": [0.0, 0.0], "m0": [0.01, 0.1]}),
                               ic=np.array([[[1, 2, 1, 1]]]))
        model.set_equilibrium_phases(eq)
        with pytest.raises(ValueError, match=r"cells with SURFACE 1 have EquilibriumPhases ic \[2\]"):
            model.initialize()

    @pytest.mark.parametrize("change, match", [
        ({"mass": [np.nan, np.nan]}, "Hfo_w in SURFACE 4: give 'area' and 'mass' together"),
        ({"sites": [np.nan, 5e-5]}, r"Hfo_w in SURFACE 4: give 'sites', or 'phase'"),
        ({"area_per_mole": [600.0, np.nan]}, "'area_per_mole' needs 'phase'"),
        ({"phase": ["Goethite", np.nan]}, r"give either \['sites', 'area', 'mass'\] or 'phase'"),
    ])
    def test_invalid_components(self, change, match):
        with pytest.raises(ValueError, match=match):
            SurfacePhases(surface_table().assign(**change))

    @pytest.mark.parametrize("options, match", [
        ({"no_edl": True, "donnan": True}, r"give only one of .* got \['no_edl', 'donnan'\]"),
        ({"only_counter_ions": True}, "'only_counter_ions' needs 'diffuse_layer' or 'donnan'"),
        ({"sites_units": "moles"}, "'sites_units' must be one of"),
    ])
    def test_invalid_options(self, options, match):
        with pytest.raises(ValueError, match=match):
            SurfacePhases(surface_table(), **options)

    @pytest.mark.parametrize("options, line", [
        ({"diffuse_layer": True}, "-diffuse_layer"),
        ({"diffuse_layer": 2e-8}, "-diffuse_layer 2.00000e-08"),
        ({"donnan": "true", "only_counter_ions": True}, "-donnan"),
    ])
    def test_diffuse_layer_options(self, tmp_path, options, line):
        surfaces = SurfacePhases(surface_table(), ic=4, **options)
        model = build_model(tmp_path, numbered_solutions())
        model.set_phases(surfaces)
        assert line in script_blocks(model.generate_phreeqc_script(), "SURFACE")["SURFACE 4"]

    def test_invalid_thickness(self):
        settings = pd.DataFrame({"block": [4], "diffuse_layer": [-1.0]})
        with pytest.raises(ValueError, match="'diffuse_layer' for block 4 in SurfacePhases settings "
                                             "must be True, False or a thickness in m, got -1.0"):
            SurfacePhases(surface_table(), settings)

    @pytest.mark.parametrize("table, options, match", [
        (lambda t: t.assign(area=[np.nan, np.nan], mass=[np.nan, np.nan]), {},
         r"Hfo_w in SURFACE 4: the first site of surface Hfo needs 'area' and 'mass' for the "
         r"electrostatic model \(set no_edl = True"),
        (lambda t: t.assign(area=[np.nan, np.nan], mass=[np.nan, np.nan]),
         {"no_edl": True, "sites_units": "density"}, "needs 'area' and 'mass' for sites_units = density"),
        (lambda t: pd.DataFrame({"block": [4], "surface": ["Hfo_w"], "phase": ["Goethite"],
                                 "phase_type": ["equilibrium_phase"], "per_mole": [0.2]}),
         {}, "needs 'area_per_mole'"),
    ])
    def test_first_site_needs_area(self, table, options, match):
        with pytest.raises(ValueError, match=match):
            SurfacePhases(table(surface_table()), **options)

    def test_area_only_on_first_site(self):
        # Hfo_s takes the area of Hfo_w; without the electrostatic model no area is needed
        SurfacePhases(surface_table())
        SurfacePhases(surface_table().assign(area=[np.nan, np.nan], mass=[np.nan, np.nan]), no_edl=True)

    def test_set_options_rejected(self):
        with pytest.raises(TypeError, match="takes its options in the settings table"):
            SurfacePhases(surface_table()).set_options(["no_edl"])

    def test_dict_input_warns(self):
        with pytest.warns(DeprecationWarning, match="SurfacePhases: dict input is deprecated"):
            surfaces = SurfacePhases({0: {"Hfo_w": [0.002, 600, 1]}})
        assert surfaces.block_numbers is None

    def test_surfaces_csv_to_dict_deprecated(self, tmp_path):
        old = tmp_path / "surfaces.csv"
        old.write_text("surface,site_name,switch,sites_mol,sp_area,num\n"
                       "Hfo_w,Goethite,equilibrium_phase,0.2,600,1\n")
        with pytest.warns(DeprecationWarning, match="surfaces_csv_to_dict is deprecated"):
            utils.surfaces_csv_to_dict(old)

    def test_dict_writer_writes_options_once(self):
        script = utils.generate_surface_block({"Hfo_w": [0.002, 600, 1], "Hfo_s": [5e-5]}, 0,
                                              options=["no_edl"])
        assert script.count("-equilibrate") == 1
        assert script.count("-no_edl") == 1


class TestOtherBlocksCommon:

    @pytest.mark.parametrize("cls, data", [
        (KineticPhases, {1: {"Calcite": {"m0": 1.0}}}),
        (SurfacePhases, {0: {"Hfo_w": [0.002]}}),
    ])
    def test_dict_input_rejects_settings(self, cls, data):
        with pytest.raises(TypeError, match="settings and options require a components DataFrame"):
            cls(data, pd.DataFrame({"block": [1], "note": ["a"]}))

    @pytest.mark.parametrize("cls, table", [
        (ExchangePhases, exchange_table), (KineticPhases, kinetic_table), (SurfacePhases, surface_table),
    ])
    def test_empty_tables_raise(self, cls, table):
        with pytest.raises(ValueError, match=f"{cls.__name__} tables define no blocks"):
            cls(table().iloc[0:0])

    def test_kinetics_components_must_be_dataframe(self):
        with pytest.raises(TypeError, match="KineticPhases components must be a pandas DataFrame"):
            KineticPhases([1, 2])

    def test_dict_kinetics_still_written(self, tmp_path):
        components, settings = tut01_solution_tables()
        model = build_model(tmp_path, Solutions(components, settings, ic=1))
        with pytest.warns(DeprecationWarning):
            kinetics = KineticPhases({1: {"Calcite": {"m0": 1e-3, "parms": [1.0, 0.6]}}})
        kinetics.set_ic(1)
        model.set_phases(kinetics)
        assert script_blocks(model.generate_phreeqc_script(), "KINETICS") == {
            "KINETICS 1": ["Calcite", "-m0 1.00000e-03", "-parms 1.00000e+00 6.00000e-01"]}
