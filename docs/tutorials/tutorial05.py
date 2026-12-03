# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Reactions in the immobile water (dual-domain mass transfer)
#
# Many sediments hold water that does not flow: water in fine-grained lenses,
# inside aggregates or in dead-end pores. Solutes reach this **immobile water**
# only by exchange with the flowing (**mobile**) water, and the chemistry there
# can differ from the chemistry along the flow paths.
#
# This tutorial models a 1D column with a fine-grained zone in its middle. The
# zone holds immobile water with **calcite**; the mobile pores hold none.
# CO₂-rich, acidic water is injected. It dissolves calcite only where it reaches
# the immobile water, and the Ca it releases returns to the mobile water by
# exchange.
#
# **How mf6rtm does it**
#
# - **MODFLOW 6** solves the transport and the mobile-immobile exchange with its
#   **IST** package (first-order exchange, coefficient ``ZETAIM``):
#   $\theta_{im}\,\partial C_{im}/\partial t = \zeta\,(C_m - C_{im}) + \theta_{im} R(C_{im})$.
# - **mf6rtm** reacts the mobile water with PhreeqcRM as usual, and the immobile
#   water with a **second PhreeqcRM instance** that has its own chemistry. Every
#   time step it reads the IST immobile concentrations, reacts them and writes
#   them back before MODFLOW finalizes the step.
#
# **Capabilities shown here:** an IST package on the tracer model, copied to every
# component by ``from_mf6``; immobile water in only part of the grid; the immobile
# chemistry written by its own ``Mup3d``; ``set_ddmt``; and the immobile output
# ``sout_immobile.csv``.

# %%
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import flopy

from mf6rtm import utils, mup3d

BASE = "." if os.path.isdir("data") else os.path.join("docs", "tutorials")
DATA = os.path.join(BASE, "data")

# %% [markdown]
# ## 1. Column and dual-domain parameters
#
# A 50 cm column in 50 cells. The mobile water content is 0.30 everywhere.
# Between 15 and 35 cm, the fine-grained zone adds 0.10 of immobile water.
#
# IST describes the immobile water with two arrays: ``POROSITY`` is the **total**
# porosity (mobile + immobile, the same as in MST) and ``VOLFRAC`` the fraction of
# it that is immobile, so $\theta_{im}$ = ``VOLFRAC`` × ``POROSITY``. Cells with
# ``VOLFRAC = 0`` have no immobile water and are not reacted.

# %%
length_units = "meters"
time_units = "days"

nlay, nrow, ncol = 1, 1, 50
Lx = 0.5
delr = Lx / ncol
delc = 1.0
top, botm = 1.0, 0.0
x = (np.arange(ncol) + 0.5) * delr                 # cell centres (m)

theta_m = 0.30                                     # mobile water content (-)
zone = (x > 0.15) & (x < 0.35)                     # fine-grained zone
theta_im = np.where(zone, 0.10, 0.0)               # immobile water content (-)
porosity = theta_m + theta_im                      # total porosity, for MST and IST
volfrac = theta_im / porosity                      # immobile fraction of the porosity
zeta = 0.5                                         # exchange coefficient ZETAIM (1/d)

v = 0.5                                            # pore velocity in the mobile water (m/d)
q = v * theta_m * delc * (top - botm)              # injection rate (m3/d)
dispersivity = 0.005                               # m
perlen = 3.0                                       # d
nstp = 150
tdis_rc = [(perlen, nstp, 1.0)]
print(f"mobile residence time {Lx / v:.1f} d, exchange time theta_im/zeta = {0.10 / zeta:.2f} d")

# %% [markdown]
# ## 2. Flow and tracer transport model with an IST package
#
# As in the quickstart, we build one ordinary flow model and one conservative
# tracer transport model. The only addition is the **IST** package on the tracer
# model. ``from_mf6`` copies it to the transport model of every component.
# ``cim_filerecord`` saves the immobile concentrations of each component
# (``<component>.cim``).

# %%
sim_ws = os.path.join(BASE, "_tutorial05_run")
sim = flopy.mf6.MFSimulation(sim_name="ddmt", sim_ws=sim_ws, exe_name="mf6")
flopy.mf6.ModflowTdis(sim, nper=1, perioddata=tdis_rc, time_units=time_units)

# --- GWF flow model ---
gwf = flopy.mf6.ModflowGwf(sim, modelname="gwf", save_flows=True)
ims_gwf = flopy.mf6.ModflowIms(sim, linear_acceleration="CG", filename="gwf.ims")
sim.register_ims_package(ims_gwf, ["gwf"])
flopy.mf6.ModflowGwfdis(gwf, length_units=length_units, nlay=nlay, nrow=nrow, ncol=ncol,
                        delr=delr, delc=delc, top=top, botm=botm, filename="gwf.dis")
flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=1.0, save_specific_discharge=True, filename="gwf.npf")
flopy.mf6.ModflowGwfic(gwf, strt=1.0, filename="gwf.ic")
flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[[(0, 0, ncol - 1), 1.0]], pname="chd", filename="gwf.chd")
flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[(0, 0, 0), q, 1.0]], auxiliary=["tracer"],
                        pname="wel", filename="gwf.wel")
flopy.mf6.ModflowGwfoc(gwf, head_filerecord="gwf.hds", budget_filerecord="gwf.cbb",
                       saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")])

# --- GWT conservative tracer model (template for from_mf6) ---
gwt = flopy.mf6.ModflowGwt(sim, modelname="tracer")
ims_gwt = flopy.mf6.ModflowIms(sim, linear_acceleration="BICGSTAB", inner_dvclose=1e-10,
                               outer_dvclose=1e-10, filename="tracer.ims")
sim.register_ims_package(ims_gwt, ["tracer"])
flopy.mf6.ModflowGwtdis(gwt, length_units=length_units, nlay=nlay, nrow=nrow, ncol=ncol,
                        delr=delr, delc=delc, top=top, botm=botm, filename="tracer.dis")
flopy.mf6.ModflowGwtic(gwt, strt=0.0, filename="tracer.ic")
flopy.mf6.ModflowGwtssm(gwt, sources=[["wel", "aux", "tracer"]], filename="tracer.ssm")
flopy.mf6.ModflowGwtadv(gwt, scheme="UPSTREAM")
flopy.mf6.ModflowGwtdsp(gwt, xt3d_off=True, alh=dispersivity, ath1=0.1 * dispersivity, filename="tracer.dsp")
flopy.mf6.ModflowGwtmst(gwt, porosity=porosity, filename="tracer.mst")
flopy.mf6.ModflowGwtist(gwt, porosity=porosity, volfrac=volfrac, zetaim=zeta, cim=0.0,
                        cim_filerecord="tracer.cim", filename="tracer.ist")
flopy.mf6.ModflowGwtoc(gwt, concentration_filerecord="tracer.ucn", saverecord=[("CONCENTRATION", "ALL")])
flopy.mf6.ModflowGwfgwt(sim, exgtype="GWF6-GWT6", exgmnamea="gwf", exgmnameb="tracer",
                        filename="tracer.gwfgwt")

# %% [markdown]
# ## 3. Chemistry of the mobile water
#
# Solution ``1`` is the background water (everywhere at the start), solution ``2``
# the CO₂-rich inflow. The mobile water gets no minerals: only aqueous speciation.
#
# The transported ``Charge`` (the charge imbalance) is positive in the background
# water and negative in the inflow. MODFLOW 6 does not transport such a sign change
# well at the outflow boundary, so a **charge offset** keeps ``Charge`` positive
# inside MODFLOW. It is set before ``initialize`` and passed again to ``run``.

# %%
sol_components = pd.read_csv(os.path.join(DATA, "tut05_solutions.csv"))
sol_settings = pd.read_csv(os.path.join(DATA, "tut05_solution_settings.csv"))
solution = mup3d.Solutions(sol_components, sol_settings, ic=1)
sol_components

# %%
model = mup3d.Mup3d.from_mf6(sim, solution, name="ddmt", gwt_name="tracer")
model.set_wd(sim_ws)
model.set_database(os.path.join(DATA, "tut01_datab.dat"))
model.set_postfix(os.path.join(DATA, "tut05_postfix.phqr"))
charge_offset = 1.0                                # mol/m3
model.set_charge_offset(charge_offset)
model.initialize()
model.set_diffusion_coeff({c: 0.0 for c in model.components})   # dispersion only, no molecular diffusion

wellchem = mup3d.ChemStress("wel", type="aux")
wellchem.set_spd([2])
model.set_chem_stress(wellchem)
model.write_simulation()

# %% [markdown]
# ## 4. Chemistry of the immobile water
#
# The immobile water gets its own PhreeqcRM YAML, written by a second ``Mup3d`` in
# its own folder. It must carry the **same components** as the mobile chemistry
# (mf6rtm checks this), so it uses the same solutions and database. Here it adds
# kinetic calcite (rate from the database).
#
# Two rules to keep in mind:
#
# - **Starting water.** The immobile water starts with the initial solution of the
#   immobile YAML (here solution ``1``). This replaces the ``CIM`` of the IST
#   package.
# - **Solids are per litre of immobile water**, as for the mobile chemistry, where
#   they are per litre of mobile water. The calcite below (0.05 mol) is per litre
#   of immobile water; per m³ of sediment it is $\theta_{im}$ × 0.05 × 1000 = 5 mol
#   in the zone.

# %%
kin_df = pd.read_csv(os.path.join(DATA, "tut05_kinetic_phases.csv"))
calcite = mup3d.KineticPhases(utils.parse_kinetics_dataframe(kin_df))
calcite.set_ic(1)
kin_df

# %%
immobile = mup3d.Mup3d("immobile", mup3d.Solutions(sol_components, sol_settings, ic=1), nlay, nrow, ncol)
immobile.set_wd(os.path.join(BASE, "_tutorial05_immobile"))
immobile.set_database(os.path.join(DATA, "tut01_datab.dat"))
immobile.set_postfix(os.path.join(DATA, "tut05_postfix.phqr"))
immobile.set_phases(calcite)
immobile.initialize()

# %% [markdown]
# ## 5. Switch on the reactions in the immobile water and run
#
# ``set_ddmt`` stores the path of the immobile YAML (relative to the model folder)
# in ``mf6rtm.toml``. Nothing else changes: the run finds the IST packages itself.

# %%
model.set_ddmt(immobile.phreeqcyaml_file)
model.save_config()

# Stage the platform's MODFLOW 6 binaries (mf6 + libmf6) into the run directory.
# pixi fetches them into ``benchmark/bin`` via the ``install-benchmark-bins`` task.
utils.prep_bins(model.wd, src_path=os.path.join(BASE, "..", "..", "benchmark", "bin"))

model.run(charge_offset=charge_offset)          # also applied to the immobile water

# %% [markdown]
# ## 6. Results
#
# The mobile water is in ``sout.csv`` as usual. The immobile water is in
# ``sout_immobile.csv``, with the same columns. Cells without immobile water hold
# **1e30** there, as MODFLOW does for inactive cells, so we drop them first.

# %%
sout = pd.read_csv(os.path.join(model.wd, "sout.csv"))
sout_im = pd.read_csv(os.path.join(model.wd, "sout_immobile.csv"))
sout_im = sout_im[sout_im["Ca"] < 1e30]
for df in (sout, sout_im):
    df["x"] = (df["col"] - 0.5) * delr
sout_im.head()

# %% [markdown]
# **Profiles along the column.** The background water is flushed out within about
# 1.5 d. Where the acidic inflow reaches the zone, calcite dissolves in the
# immobile water: Ca there rises and the pH is buffered. The Ca returns to the
# mobile water by exchange, so mobile Ca increases across the zone and stays
# constant downstream, where there is no immobile water.

# %%
times = [0.5, 1.5, 3.0]
colors = ["#2a78d6", "#eb6834", "#1baf7a"]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
for t, c in zip(times, colors):
    m = sout[np.isclose(sout["time_d"], t)]
    im = sout_im[np.isclose(sout_im["time_d"], t)]
    axs[0].plot(m["x"], m["Ca"] * 1e3, color=c, label=f"mobile, t = {t} d")
    axs[0].plot(im["x"], im["Ca"] * 1e3, "--", color=c, label=f"immobile, t = {t} d")
    axs[1].plot(m["x"], m["pH"], color=c)
    axs[1].plot(im["x"], im["pH"], "--", color=c)
    axs[2].plot(im["x"], im["Calcite"], "--", color=c)
for ax in axs:
    ax.axvspan(0.15, 0.35, color="0.92", zorder=0)
    ax.set_xlabel("distance (m)")
    ax.grid(alpha=0.3)
axs[0].set_ylabel("Ca (mmol/L)")
axs[1].set_ylabel("pH (-)")
axs[2].set_ylabel("calcite (mol per L immobile water)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="outside right center", fontsize=8)
fig.suptitle("Grey: fine-grained zone with immobile water")

# %% [markdown]
# **At the outlet.** Without the immobile water the outflow would carry no Ca
# after the background water has left (the inflow has none). The calcite in the
# immobile water keeps releasing Ca, so the outflow reaches a steady Ca level
# set by the dissolution rate and the exchange coefficient.

# %%
out = sout[sout["col"] == ncol].sort_values("time_d")
fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
ax.plot(out["time_d"], out["Ca"] * 1e3, color="#2a78d6", label="Ca")
ax.plot(out["time_d"], out["Cl"] * 1e3, color="0.5", ls=":", label="Cl (conservative, from the inflow)")
ax.set_xlabel("time (d)")
ax.set_ylabel("outlet concentration (mmol/L)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

# %% [markdown]
# ## 7. Where to go next
#
# - **Immobile concentrations from MODFLOW.** ``<component>.cim`` holds the IST
#   immobile concentrations (mol/m³) after the reactions of each step; the
#   MODFLOW budget lists the exchange as ``IMMOBILE_DOMAIN``.
# - **Reactions in both waters.** Give the mobile ``Mup3d`` its own phases as
#   usual; each water then reacts with its own PhreeqcRM.
# - **Benchmark.** ``benchmark/ex10.ipynb`` compares the immobile reactions with
#   MODFLOW 6 IST decay and with PHREEQC stagnant cells, and closes the mass
#   balance from the MODFLOW budget.
