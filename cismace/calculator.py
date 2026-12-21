"""ASE calculator for the ground state or one excited state (adiabatic, in energy order)."""
import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from .predict import parse_state, predict
from .properties import E_ANGSTROM_TO_DEBYE


class CISMACECalculator(Calculator):
    """Energy and forces of ``state`` ("S0", "S1", …, "T1", …): E = E_S0 + ω_state, F = −∇E.

    ``model`` is a loaded :class:`cismace.CISMACE` (see :func:`cismace.load_model`). E_S0 and its gradient come from the model itself,
    or from ``s0_calculator`` (any ASE calculator, e.g. the S0-only MACE of :func:`cismace.load_s0_mace`), with ω_state and its gradient
    from CIS-MACE. Besides "energy", "forces" and "dipole" (the state's dipole in e·Å), ``calc.results`` holds every output of
    :func:`cismace.predict` for the current geometry: excitation energies, transition dipoles, oscillator strengths, excited-state and
    excited-to-excited dipoles and spin–orbit couplings.
    """

    implemented_properties = ["energy", "free_energy", "forces", "dipole"]

    def __init__(self, model, state="S0", s0_calculator=None, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.state = state
        self.kind, self.n = parse_state(state)
        self.s0_calculator = s0_calculator

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        want = ["S0"] if self.n == 0 else ["S0", self.state]
        res = predict(self.model, [self.atoms], gradients=want, triplets=True)[0]
        grad = res["gradient_S0"].astype(np.float64)
        energy = float(res["energy_s0"])
        if self.s0_calculator is not None:                                     # S0 from another model
            a = self.atoms.copy()
            a.calc = self.s0_calculator
            energy = float(a.get_potential_energy())
            grad = -np.asarray(a.get_forces(), np.float64)
            res["energy_s0_external"] = np.asarray(energy)
        if self.n == 0:
            dipole = res["ground_dipole"]
        else:
            key = "singlet" if self.kind == "S" else "triplet"
            energy += float(res[f"{key}_energy"][self.n - 1])
            grad = grad + res[f"gradient_{self.state}"]
            dipole = res[f"{key}_dipole"][self.n - 1]
        self.results.update({k: v for k, v in res.items() if not k.startswith("gradient_")})
        self.results["energy"] = self.results["free_energy"] = energy
        self.results["forces"] = -grad
        self.results["dipole"] = np.asarray(dipole, np.float64) / E_ANGSTROM_TO_DEBYE
