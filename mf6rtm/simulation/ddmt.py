"""Reactions in the immobile water of a dual-domain (mobile-immobile) model.

MODFLOW 6 solves transport and the mobile-immobile exchange with the IST package.
mf6rtm reacts the immobile water with a second PhreeqcRM instance: each reactive
time step, the immobile concentrations (IST ``CIMNEW``) are read, reacted and
written back before MODFLOW finalizes the step, as is done for the mobile ``X``.

Conventions
-----------
* Immobile water content per cell: ``theta_im = VOLFRAC * POROSITY`` of the IST
  package. Cells with ``theta_im = 0`` hold no immobile water and are not reacted.
* As in MF6 IST, the immobile water is not scaled by the cell saturation (only the
  exchange is), so it reacts as saturated, also in partially saturated cells.
* Starting immobile water: the immobile YAML. Its initial concentrations are
  written into ``CIMNEW`` before the first time step; the IST ``CIM`` input is
  overwritten (a warning is printed if it differs).
* Solids: as in the mobile YAML written by Mup3d (PhreeqcRM porosity 1,
  representative volume 1, solid units per litre of water), so immobile solid
  amounts are per litre of immobile water. The amount per bulk volume is
  ``theta_im`` times the YAML amount.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from mf6rtm import utils
from mf6rtm.simulation.phreeqcbmi import PhreeqcBMI

if TYPE_CHECKING:  # pragma: no cover
    from mf6rtm.simulation.solver import Mf6RTM


class ImmobileChemistry:
    """Second PhreeqcRM instance reacting the immobile water of IST packages.

    Parameters
    ----------
    mf6rtm : Mf6RTM
        The reactive transport instance (mobile PhreeqcRM, MF6 API, settings).
    yaml : str or Path
        Immobile PhreeqcRM YAML; a relative path is taken from the model folder.
    """

    def __init__(self, mf6rtm: Mf6RTM, yaml: str | Path) -> None:
        self.mf6rtm = mf6rtm
        yaml = Path(yaml)
        self.yaml = yaml if yaml.is_absolute() else Path(mf6rtm.wd) / yaml
        self.phreeqcbmi = None
        self.addresses = {}
        self.theta_im = None
        self.mask = None

    # ------------------------------------------------------------------ prepare
    def prepare(self) -> None:
        """Find the IST packages, build the immobile PhreeqcRM and set the starting water."""
        self.addresses = self._find_ist_addresses()
        self.theta_im = self._immobile_water_content()
        self.phreeqcbmi = self._build_phreeqcbmi()
        self._check_components()
        self.mask = self._reaction_mask()
        self._set_starting_water()

    def _find_ist_addresses(self) -> dict[str, str]:
        """MF6 memory path of the IST package of each reactive transport model, by component."""
        variables = self.mf6rtm.mf6api.get_input_var_names()
        addresses = {}
        for component, model_name in self.mf6rtm.component_model_dict.items():
            prefix = f"{model_name.upper()}/"
            # IST packages are the ones holding CIMNEW (names are user-defined)
            ist = [v[: -len("/CIMNEW")] for v in variables if v.startswith(prefix) and v.endswith("/CIMNEW")]
            if len(ist) != 1:
                raise ValueError(f"DDMT needs exactly one IST package in transport model '{model_name}', found {len(ist)}")
            addresses[component] = ist[0]
        return addresses

    def _immobile_water_content(self) -> np.ndarray:
        """theta_im = VOLFRAC * POROSITY of the IST package (same for all components)."""
        mf6api = self.mf6rtm.mf6api
        thetas = [mf6api.get_value(f"{address}/VOLFRAC") * mf6api.get_value(f"{address}/POROSITY") for address in self.addresses.values()]
        for theta in thetas[1:]:
            if not np.allclose(theta, thetas[0]):
                raise ValueError("The IST packages of the transport models hold different immobile water contents")
        return np.asarray(thetas[0], dtype=float)

    def _build_phreeqcbmi(self) -> PhreeqcBMI:
        """Load the immobile YAML in its own folder, where its file names are resolved."""
        from mf6rtm.mup3d.base import working_dir  # lazy: mup3d imports the solver

        if not self.yaml.exists():
            raise FileNotFoundError(f"Immobile YAML not found: {self.yaml}")
        with working_dir(self.yaml.parent):
            phreeqcbmi = PhreeqcBMI(str(self.yaml))
        phreeqcbmi._prepare_phreeqcrm_bmi()
        phreeqcbmi.SetTimeConversion(self.mf6rtm.time_conversion)
        return phreeqcbmi

    def _check_components(self) -> None:
        """Mobile and immobile chemistry must transport the same components in the same order."""
        mobile = [str(c) for c in self.mf6rtm.phreeqcbmi.components]
        immobile = [str(c) for c in self.phreeqcbmi.components]
        if mobile != immobile:
            raise ValueError(f"Mobile and immobile components differ: {mobile} != {immobile}")

    def _reaction_mask(self) -> np.ndarray:
        """1 for cells with immobile water, 0 elsewhere and in no_react_cells."""
        mask = np.where(self.theta_im > 0.0, 1.0, 0.0)
        if self.mf6rtm.no_react_idx is not None:
            mask[self.mf6rtm.no_react_idx] = 0.0
        return mask

    def _set_starting_water(self) -> None:
        """Write the immobile YAML's initial concentrations into CIMNEW (the IST CIM input is replaced)."""
        start = self._from_phreeqcrm()
        current = self._read_cimnew()
        has_water = self.theta_im > 0.0
        if not np.allclose(current[:, has_water], start[:, has_water], rtol=1e-6, atol=1e-12):
            warnings.warn("DDMT: IST CIM replaced by the starting immobile water of the immobile YAML", stacklevel=2)
        self._write_cimnew(start)

    # ------------------------------------------------------------------ react
    def react(self, dt: float, time: float) -> None:
        """React the immobile water over dt, ending at time (MF6 time units), and write CIMNEW."""
        transported = self._read_cimnew()
        to_react = transported.copy()
        if self.mf6rtm.min_concentration is not None:  # same floor as for the mobile water
            floor = utils.concentration_l_to_m3(self.mf6rtm.min_concentration)
            for i, component in enumerate(self.phreeqcbmi.components):
                if str(component).lower() != "charge":
                    np.clip(to_react[i], floor, None, out=to_react[i])
        self.phreeqcbmi.SetConcentrations(utils.concentration_m3_to_l(to_react.ravel()))
        self.phreeqcbmi._set_ctime(self.mf6rtm.ctime)
        self.phreeqcbmi._get_kper_kstp_from_mf6api(self.mf6rtm.mf6api)
        self.phreeqcbmi.sat_now = np.where(self.theta_im > 0.0, 1.0, 0.0)
        self.phreeqcbmi._solve_phreeqcrm(dt, diffmask=self.mask.copy(), time=time)
        reacted = self._from_phreeqcrm()
        skipped = self.mask == 0
        reacted[:, skipped] = transported[:, skipped]
        self._write_cimnew(reacted)

    def _from_phreeqcrm(self) -> np.ndarray:
        """Immobile PhreeqcRM concentrations as (ncomps, nxyz) in mol/m3."""
        conc = utils.concentration_l_to_m3(self.phreeqcbmi.GetConcentrations())
        return np.reshape(conc, (self.phreeqcbmi.ncomps, self.mf6rtm.nxyz))

    def _read_cimnew(self) -> np.ndarray:
        """CIMNEW of all components as (ncomps, nxyz) in mol/m3, charge offset removed."""
        conc = np.empty((self.phreeqcbmi.ncomps, self.mf6rtm.nxyz), dtype=np.float64)
        for i, component in enumerate(self.phreeqcbmi.components):
            conc[i] = self.mf6rtm.mf6api.get_value(f"{self.addresses[str(component)]}/CIMNEW")
            if str(component).lower() == "charge":
                conc[i] -= self.mf6rtm.charge_offset
        return conc

    def _write_cimnew(self, conc: np.ndarray) -> None:
        """Write (ncomps, nxyz) mol/m3 to CIMNEW, adding the charge offset."""
        for i, component in enumerate(self.phreeqcbmi.components):
            values = np.array(conc[i], dtype=np.float64)
            if str(component).lower() == "charge":
                values += self.mf6rtm.charge_offset
            self.mf6rtm.mf6api.set_value(f"{self.addresses[str(component)]}/CIMNEW", values)

    # ------------------------------------------------------------------ finalize
    def finalize(self) -> None:
        """Close the immobile PhreeqcRM."""
        if self.phreeqcbmi is not None:
            self.phreeqcbmi.finalize()
