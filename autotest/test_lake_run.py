"""A model with a lake runs through mf6rtm, and the lake does not change the coupling.

Five cells in a row, a lake on top of the middle one that loses water to the
aquifer. In the second case the lake sits inside the grid: the middle cell is
removed (IDOMAIN 0), and the lake loses water sideways to the cells beside it
and down to a second layer below. The lake water carries a tracer (Tr); the aquifer starts without it.
Na, Cl and Tr do not react, so the reactive run must give the same cell and
lake concentrations as the run without reactions (plain MODFLOW 6 transport).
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

NCOL = 5
NSTP = 10
LAKE_CELL = (0, 0, 2)


def build_lake_model(model, lake_conc, inside=False):
    nlay = 2 if inside else 1
    botm = [0.0, -1.0][:nlay]
    idomain = np.ones((nlay, 1, NCOL), dtype=int)
    if inside:
        idomain[LAKE_CELL] = 0
        # a lake needs a vertical connection for its surface area
        connections = [
            (0, 0, (0, 0, LAKE_CELL[2] - 1), "HORIZONTAL", 0.05, 0.0, 0.0, 0.5, 1.0),
            (0, 1, (0, 0, LAKE_CELL[2] + 1), "HORIZONTAL", 0.05, 0.0, 0.0, 0.5, 1.0),
            (0, 2, (1, 0, LAKE_CELL[2]), "VERTICAL", 0.05, 0.0, 0.0, 0.0, 0.0),
        ]
    else:
        connections = [(0, 0, LAKE_CELL, "VERTICAL", 0.05, 0.0, 0.0, 0.0, 0.0)]
    sim = flopy.mf6.MFSimulation(sim_name=model.name, sim_ws=model.wd, exe_name="mf6")
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(float(NSTP), NSTP, 1.0)], time_units="days")

    gwf = flopy.mf6.ModflowGwf(sim, modelname="gwf", save_flows=True)
    ims = flopy.mf6.ModflowIms(sim, filename="gwf.ims", outer_dvclose=1e-9, inner_dvclose=1e-10,
                               linear_acceleration="BICGSTAB")
    sim.register_ims_package(ims, ["gwf"])
    flopy.mf6.ModflowGwfdis(gwf, nlay=nlay, nrow=1, ncol=NCOL, delr=1.0, delc=1.0, top=1.0, botm=botm,
                            idomain=idomain)
    flopy.mf6.ModflowGwfic(gwf, strt=1.5)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=1.0, save_specific_discharge=True, save_saturation=True)
    flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.1, iconvert=0, transient={0: True})
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[((k, 0, c), 1.5) for k in range(nlay) for c in (0, NCOL - 1)])
    # lake stage (3.0) stays above the aquifer head (1.5), so the lake only loses water
    flopy.mf6.ModflowGwflak(
        gwf, pname="LAK-1", nlakes=1, noutlets=0,
        packagedata=[(0, 3.0, len(connections))],
        connectiondata=connections,
    )
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="gwf.hds", saverecord=[("HEAD", "ALL")])

    for c in model.components:
        gwt = flopy.mf6.ModflowGwt(sim, modelname=c)
        # H and O are about 1.1e5 mol/m3, so a tighter absolute close is below double precision
        ims = flopy.mf6.ModflowIms(sim, filename=f"{c}.ims", outer_dvclose=1e-9, inner_dvclose=1e-10,
                                   linear_acceleration="BICGSTAB")
        sim.register_ims_package(ims, [c])
        flopy.mf6.ModflowGwtdis(gwt, nlay=nlay, nrow=1, ncol=NCOL, delr=1.0, delc=1.0, top=1.0, botm=botm,
                                idomain=idomain)
        flopy.mf6.ModflowGwtic(gwt, strt=np.reshape(model.sconc[c], idomain.shape))
        flopy.mf6.ModflowGwtadv(gwt, scheme="UPSTREAM")
        flopy.mf6.ModflowGwtmst(gwt, porosity=0.3)
        flopy.mf6.ModflowGwtssm(gwt)
        flopy.mf6.ModflowGwtlkt(gwt, pname="LKT-1", flow_package_name="LAK-1",
                                packagedata=[(0, lake_conc[c])],
                                concentration_filerecord=f"{c}.lkt.ucn")
        flopy.mf6.ModflowGwtoc(gwt, concentration_filerecord=f"{c}.ucn",
                               saverecord=[("CONCENTRATION", "ALL")])
        flopy.mf6.ModflowGwfgwt(sim, exgtype="GWF6-GWT6", exgmnamea="gwf", exgmnameb=c, filename=f"{c}.gwfgwt")
    sim.write_simulation(silent=True)


def read_concentrations(wd, components):
    cells, lake = {}, {}
    for c in components:
        cells[c] = flopy.utils.HeadFile(os.path.join(wd, f"{c}.ucn"), text="CONCENTRATION").get_alldata()
        lake[c] = flopy.utils.HeadFile(os.path.join(wd, f"{c}.lkt.ucn"), text="CONCENTRATION").get_alldata()
    return cells, lake


@pytest.mark.parametrize("inside", [False, True], ids=["on_top", "inside_grid"])
def test_lake_run(inside):
    prefix = "test08_lake_inside" if inside else "test08_lake"
    # solution 1 is the aquifer water, solution 2 the lake water with the tracer
    waters = pd.DataFrame(
        [(1, "pH", 7.0), (1, "Na", 1e-3), (1, "Cl", 1e-3), (1, "Tr", 0.0),
         (2, "pH", 7.0), (2, "Na", 1e-3), (2, "Cl", 1e-3), (2, "Tr", 1e-3)],
        columns=["block", "element", "conc"],
    )
    solution = mup3d.Solutions(waters, ic=1)
    model = mup3d.Mup3d(prefix, solution, 2 if inside else 1, 1, NCOL)
    model.set_wd(os.path.join(cwd, prefix))
    model.set_postfix(os.path.join(dataws, "test06_postfix.phqr"))
    model.set_database(os.path.join(databasews, "decay1d_datab.dat"))
    model.initialize()

    # lake water is solution 2, converted to one value per component the way a well inflow is
    lakechem = mup3d.ChemStress("wel")
    lakechem.set_spd([2])
    model.set_chem_stress(lakechem)
    lake_conc = dict(zip(model.components, model.wel.data[0]))
    assert lake_conc["Tr"] > 0

    build_lake_model(model, lake_conc, inside=inside)

    assert model.run(reactive=False, libname=lib_name)
    plain_cells, plain_lake = read_concentrations(model.wd, model.components)
    assert model.run(reactive=True, libname=lib_name)
    cells, lake = read_concentrations(model.wd, model.components)

    # the tracer reached the aquifer, so the test is not trivially passing
    assert plain_cells["Tr"][-1].max() > 0.01 * lake_conc["Tr"]
    for c in model.components:
        np.testing.assert_allclose(cells[c], plain_cells[c], rtol=1e-6, atol=1e-12, err_msg=c)
        np.testing.assert_allclose(lake[c], plain_lake[c], rtol=1e-6, atol=1e-12, err_msg=c)
