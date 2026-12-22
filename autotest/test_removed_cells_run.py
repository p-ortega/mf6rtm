"""Cells removed by IDOMAIN do not change the results in the cells MODFLOW 6 solves.

A reactive column (water without calcium flushes a calcite and dolomite column, as in
test01) is run twice: on its own, and as the middle row of a three-row grid whose other
rows are removed with IDOMAIN 0, -1 and -2. The column must give the same concentrations
and selected output in both runs, and the removed cells must show 1e30 in sout.csv.
"""
import os
import platform
from pathlib import Path

import flopy
import numpy as np
import pandas as pd
import pytest

from mf6rtm import mup3d

cwd = os.path.abspath(os.path.dirname(__file__))
dataws = os.path.join(cwd, "data")
databasews = os.path.join(cwd, "database")

env_path = Path(os.environ["CONDA_PREFIX"])
if "linux" in platform.platform().lower():
    lib_name = env_path / "bin" / "libmf6.so"
elif "darwin" in platform.platform().lower() or "macos" in platform.platform().lower():
    lib_name = env_path / "bin" / "libmf6.dylib"
else:
    lib_name = env_path / "Scripts" / "libmf6.dll"

NCOL = 10
NSTP = 8
DELR = 0.01
Q = 0.007  # injection rate, m3/d
# rows around the column: every value below 1 removes the cell
REMOVED_ROW_TOP = [0, -1, -2, 0, -1, -2, 0, -1, -2, 0]
REMOVED_ROW_BOTTOM = [-2] * NCOL


def chemistry():
    waters = pd.DataFrame(
        [(1, "pH", 9.91), (1, "pe", 4.0), (1, "C(+4)", 1.23e-4), (1, "Ca", 1.23e-4),
         (1, "Cl", 0.0), (1, "Mg", 0.0),
         (2, "pH", 7.0), (2, "pe", 4.0), (2, "C(+4)", 0.0), (2, "Ca", 0.0),
         (2, "Cl", 2e-3), (2, "Mg", 1e-3)],
        columns=["block", "element", "conc"],
    )
    phases = pd.DataFrame(
        [(1, "Calcite", 0.0, 1.220625e-4), (1, "Dolomite", 0.0, 0.0)],
        columns=["block", "phase", "si", "m0"],
    )
    return mup3d.Solutions(waters, ic=1), mup3d.EquilibriumPhases(phases, ic=1)


def grid(removed, gridtype):
    """IDOMAIN, number of rows, and a function from column number to cell id."""
    if removed:
        idomain = np.array([REMOVED_ROW_TOP, [1] * NCOL, REMOVED_ROW_BOTTOM])
        row = 1
    else:
        idomain = np.ones((1, NCOL), dtype=int)
        row = 0
    nrow = idomain.shape[0]
    if gridtype == "dis":
        return idomain.reshape(1, nrow, NCOL), nrow, lambda c: (0, row, c)
    return idomain.reshape(1, nrow * NCOL), nrow, lambda c: (0, row * NCOL + c)


def add_dis(model, gridtype, idomain, nrow, kind):
    if gridtype == "dis":
        cls = flopy.mf6.ModflowGwfdis if kind == "gwf" else flopy.mf6.ModflowGwtdis
        cls(model, nlay=1, nrow=nrow, ncol=NCOL, delr=DELR, delc=1.0, top=1.0, botm=0.0, idomain=idomain)
        return
    # vertex grid with the same cells as the DIS grid, vertices clockwise
    vertices = [[i * (NCOL + 1) + j, j * DELR, float(nrow - i)]
                for i in range(nrow + 1) for j in range(NCOL + 1)]
    cell2d = []
    for r in range(nrow):
        for c in range(NCOL):
            tl = r * (NCOL + 1) + c
            cell2d.append([r * NCOL + c, (c + 0.5) * DELR, nrow - r - 0.5, 4,
                           tl, tl + 1, tl + NCOL + 2, tl + NCOL + 1])
    cls = flopy.mf6.ModflowGwfdisv if kind == "gwf" else flopy.mf6.ModflowGwtdisv
    cls(model, nlay=1, ncpl=nrow * NCOL, nvert=len(vertices), vertices=vertices, cell2d=cell2d,
        top=1.0, botm=0.0, idomain=idomain)


def build_column(model, gridtype, removed):
    idomain, nrow, cell = grid(removed, gridtype)
    sim = flopy.mf6.MFSimulation(sim_name=model.name, sim_ws=model.wd, exe_name="mf6")
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(4.0, NSTP, 1.0)], time_units="days")

    gwf = flopy.mf6.ModflowGwf(sim, modelname="gwf", save_flows=True)
    ims = flopy.mf6.ModflowIms(sim, filename="gwf.ims", outer_dvclose=1e-10, inner_dvclose=1e-12,
                               linear_acceleration="BICGSTAB")
    sim.register_ims_package(ims, ["gwf"])
    add_dis(gwf, gridtype, idomain, nrow, "gwf")
    flopy.mf6.ModflowGwfic(gwf, strt=1.0)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=1.0, save_specific_discharge=True, save_saturation=True)
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[cell(0), Q, *model.wel.data[0]]],
                            auxiliary=model.components, pname="wel")
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[[cell(NCOL - 1), 1.0]])
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="gwf.hds", saverecord=[("HEAD", "ALL")])

    for c in model.components:
        gwt = flopy.mf6.ModflowGwt(sim, modelname=c)
        ims = flopy.mf6.ModflowIms(sim, filename=f"{c}.ims", outer_dvclose=1e-12, inner_dvclose=1e-14,
                                   linear_acceleration="BICGSTAB")
        sim.register_ims_package(ims, [c])
        add_dis(gwt, gridtype, idomain, nrow, "gwt")
        flopy.mf6.ModflowGwtic(gwt, strt=model.sconc[c].reshape(idomain.shape))
        flopy.mf6.ModflowGwtadv(gwt, scheme="UPSTREAM")
        flopy.mf6.ModflowGwtdsp(gwt, alh=0.005, ath1=0.0005)
        flopy.mf6.ModflowGwtmst(gwt, porosity=0.35)
        flopy.mf6.ModflowGwtssm(gwt, sources=[("wel", "AUX", c)])
        flopy.mf6.ModflowGwtoc(gwt, concentration_filerecord=f"{c}.ucn",
                               saverecord=[("CONCENTRATION", "ALL")])
        flopy.mf6.ModflowGwfgwt(sim, exgtype="GWF6-GWT6", exgmnamea="gwf", exgmnameb=c,
                                filename=f"{c}.gwfgwt")
    sim.write_simulation(silent=True)
    return idomain


def run_column(prefix, gridtype, removed):
    solution, phases = chemistry()
    nrow = 3 if removed else 1
    if gridtype == "dis":
        model = mup3d.Mup3d(prefix, solution, 1, nrow, NCOL)
    else:
        model = mup3d.Mup3d(prefix, solution, 1, ncpl=nrow * NCOL)
    model.set_wd(os.path.join(cwd, prefix))
    model.set_postfix(os.path.join(dataws, "test01_postfix.phqr"))
    model.set_database(os.path.join(databasews, "pht3d_datab.dat"))
    model.set_phases(phases)
    model.initialize()
    wellchem = mup3d.ChemStress("wel")
    wellchem.set_spd([2])
    model.set_chem_stress(wellchem)
    idomain = build_column(model, gridtype, removed)
    assert model.run(reactive=True, libname=lib_name)

    conc = {c: flopy.utils.HeadFile(os.path.join(model.wd, f"{c}.ucn"), text="CONCENTRATION")
            .get_alldata().reshape(NSTP, -1) for c in model.components}
    sout = pd.read_csv(os.path.join(model.wd, "sout.csv"))
    return model, idomain.ravel(), conc, sout


@pytest.mark.parametrize("gridtype", ["dis", "disv"])
def test_removed_cells_give_same_results(gridtype):
    model, _, plain_conc, plain_sout = run_column(f"test09_{gridtype}_plain", gridtype, removed=False)
    _, idomain, conc, sout = run_column(f"test09_{gridtype}_removed", gridtype, removed=True)
    column = np.where(idomain > 0)[0]
    removed = np.where(idomain < 1)[0]
    assert len(column) == NCOL

    # calcite dissolved at the inlet, so the chemistry did something
    assert plain_sout["Calcite"].iloc[-NCOL] < 0.9 * 1.220625e-4

    for c in model.components:
        np.testing.assert_allclose(conc[c][:, column], plain_conc[c], rtol=1e-10, atol=1e-14, err_msg=c)
        np.testing.assert_array_equal(conc[c][:, removed], 1e30)

    chem = [h for h in plain_sout.columns if h not in ("time_d", "cell", "layer", "row", "col", "cell2d")]
    ncells = len(idomain)
    assert len(sout) == NSTP * ncells
    steps = sout[chem].to_numpy().reshape(NSTP, ncells, len(chem))
    plain_steps = plain_sout[chem].to_numpy().reshape(NSTP, NCOL, len(chem))
    np.testing.assert_allclose(steps[:, column], plain_steps, rtol=1e-10, atol=1e-14)
    assert (steps[:, removed] >= 1e29).all()
