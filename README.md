# TDMASH

> **Archived historical reference.** TDMASH_pack is read-only. The
> `v0.1.0` and `v0.1.1` snapshots remain available. The maintained
> implementation for the TDMASH paper is on
> [RADIANT main](https://github.com/ruiyiQM/RADIANT/tree/main).
> It includes analytic Z-vector NACs, gauge-invariant coherence momentum
> rescaling, optional time-reversible hopping, and the frozen
> [ensemble initial conditions](https://github.com/ruiyiQM/RADIANT/blob/main/initial_conditions/ensemble_ic.npz).

Surface Hopping Dynamics on Adiabatic States Propagated with Real-Time TDDFT.

**Implemented by:** Ruiyi Zhou (ETH Zurich) —
[ruiyi.zhou@phys.chem.ethz.ch](mailto:ruiyi.zhou@phys.chem.ethz.ch)

This repository contains the reference implementation accompanying

> R. Zhou and J. O. Richardson, *Surface Hopping Dynamics on Adiabatic States
> Propagated with Real-Time TDDFT*, arXiv:2610.41686 (2026).
> [https://doi.org/10.48550/arXiv.2610.41686](https://doi.org/10.48550/arXiv.2610.41686)

**Version used in the paper.** Release `v0.1.0` of this repository is the
reference implementation for the paper above. The `main` branch now receives
only bug fixes. Further development, including additional dynamics methods
and electronic-structure backends, continues in
[RADIANT](https://github.com/ruiyiQM/RADIANT).

The code propagates two Kohn–Sham determinants — the ground state and a
ΔSCF excited state — simultaneously along a nuclear trajectory using an
energy-scaled time-dependent Kohn–Sham equation,

    i ∂ψ_n/∂t = α H_KS ψ_n ,

in which the scaling factor `α > 1` widens the separation between the
electronic and nuclear timescales so that each determinant follows its own
adiabatic branch without a static SCF calculation at every step. Nonadiabatic
couplings are then extracted from the propagated states in a Dynamical
Transition Orbital (DTO) gauge, and the nuclei are driven by the Mapping
Approach to Surface Hopping (MASH).


## Installation

Requires Python >= 3.9. The only external dependencies are `pyscf`, `numpy`,
`scipy` and `matplotlib`, all of which are installed automatically:

```bash
git clone https://github.com/ruiyiQM/TDMASH_pack.git
cd TDMASH_pack
pip install -e .
```

The `-e` (editable) install is recommended while developing, so that changes to
the source take effect without reinstalling. Afterwards the package is
importable from anywhere:

```python
from tdmash import TDRKSSimulation, MASH, FixedPathDynamics
```

## Repository layout

```
src/tdmash/        the importable package
examples/          runnable input scripts for trans-diimide
scripts/           utilities for generating initial conditions
initial_conditions/  initial conditions; ensemble_ic.npz is the set used for the paper's ensemble
```

### Modules

| Module | Purpose |
| --- | --- |
| `tdmash.TDRHF`, `tdmash.TDRKS` | Spin-restricted real-time propagators (HF and KS) |
| `tdmash.TDUHF`, `tdmash.TDUKS` | Spin-unrestricted counterparts |
| `tdmash.Anderson` | Anderson mixing, used to accelerate the predictor-corrector iteration |
| `tdmash.MOM` | Maximum-overlap method, used to prepare the ΔSCF excited state at the first step |
| `tdmash.TDOverlap`, `tdmash.TDUOverlap` | Many-electron overlaps and the DTO gauge fixing |
| `tdmash.Spin` | MASH mapping variables, hopping criterion and momentum rescaling |
| `tdmash.FD` | Finite-difference nonadiabatic coupling vectors |
| `tdmash.Verlet` | Velocity Verlet nuclear integrator |
| `tdmash.Ehrenfest` | Driver for fixed-path runs (`FixedPathDynamics`): nuclei on the excited-state surface, mapping variables propagated as a diagnostic, no hops |
| `tdmash.MASH` | Surface-hopping driver (`MASH`) |
| `tdmash.Wigner`, `tdmash.sampler` | Wigner sampling of nuclear initial conditions and of the initial mapping variables |

### Electronic propagation

Two propagation schemes are available, selected with the `propagation_method`
argument of the simulation classes:

- `'predictor_corrector'` — Crank-Nicolson with a plain predictor-corrector
  iteration for the midpoint Fock matrix.
- `'accelerated'` — the same scheme with Anderson mixing applied to the Fock
  matrix, which converges the iteration in far fewer cycles in the stiff,
  large-`α` regime. **This is the scheme used for the published results** and
  the one all the examples select.

### Treatment of frustrated hops

`MASH.py` calls `Spin.rescale_momentum_on_hop_v4`, in which a frustrated hop
reflects the entire spin vector without rescaling the momentum. This scheme was
adopted because the mapping variables can cross the equator of the Bloch sphere
repeatedly in this setting, and reflecting the spin alone prevents those
repeated crossings from accumulating spurious changes in the nuclear
trajectory.

`Spin.py` retains the earlier variants `v0`-`v3` for reference; they are not
used by the published results.

## Examples

All examples treat *trans*-diimide (N2H2) with the 6-31G* basis.

| Script | What it does |
| --- | --- |
| `examples/run_fixed_path_rks.py` | Single trajectory with the nuclei held on the excited-state surface, no hopping. This is the input used for Secs. 4.2-4.5 of the paper. |
| `examples/run_fixed_path_uks.py` | The same, in the unrestricted formalism |
| `examples/run_mash_rks.py` | Full MASH dynamics with state-specific forces and momentum rescaling |
| `examples/setup.py`, `examples/run_single.py` | Batch driver that generates and launches one directory per trajectory for an ensemble run |

```bash
python examples/run_fixed_path_rks.py
```

## Initial conditions

`initial_conditions/ensemble_ic.npz` holds the 100 initial conditions that were
actually used for the ensemble results in the paper (arrays `coords` and `vel`
of shape `(100, 4, 3)` and `spin` of shape `(100, 3)`; atomic units, in the
legacy Bloch-vector convention described below). Its SHA-256 checksum is
`eed733936ff2e73a6088838efe97ab1015f8644eb7529b5880d6adb2dd11d174`. Entry `i`
(zero-based) corresponds to `structure_{i+1}` of the production runs.

The files `wigner_coords_100.npy`, `wigner_velocities_100.npy`,
`wigner_spin_100.npy` and `wigner_structures_100.xyz` were shipped with
release `v0.1.0`. Their spin vectors are identical to those in
`ensemble_ic.npz`, but their coordinates and velocities are a different set of
samples (largest difference 0.67 bohr in the coordinates), so they do **not**
reproduce the paper's ensemble. They are kept unchanged for backward
compatibility. `wigner_spin_100.npy` is an `.npz` container; load it with
`np.load(..., allow_pickle=False)["spin"]`.

The random seed and the Hessian used to generate the production set were not
recorded, so `scripts/generate_NHNH_Wigner.py` is a sampling example and is not
guaranteed to regenerate `ensemble_ic.npz`.

In the legacy Bloch convention used by the stored spins, `z = |c0|^2 - |c1|^2`,
so `S_z < 0` is the initially excited state (index 1). The convention in the
paper is `S_z = |c1|^2 - |c0|^2`.

`tdmash.Wigner` implements the nuclear sampling and `tdmash.sampler` the
Bloch-sphere sampling of the initial mapping variables.

## Notes

- Times in the code are in atomic units (1 a.u. = 0.0242 fs). The published
  calculations use an electronic and nuclear time step of 0.4 a.u.
- A larger `α` requires a smaller time step, since the phase accumulated per
  step grows in proportion to `α`.

## License

Released under the MIT License; see [`LICENSE`](LICENSE). The permissive terms
are deliberate: they allow the code to be incorporated into other packages,
including ones that are not themselves openly licensed.

## Citation

If you use this code, please cite:

> Zhou, R.; Richardson, J. O. Surface Hopping Dynamics on Adiabatic States
> Propagated with Real-Time TDDFT. *arXiv* **2026**, arXiv:2610.41686.
> [https://doi.org/10.48550/arXiv.2610.41686](https://doi.org/10.48550/arXiv.2610.41686)

```bibtex
@misc{zhou2026surface,
  author        = {Zhou, Ruiyi and Richardson, Jeremy O.},
  title         = {Surface Hopping Dynamics on Adiabatic States Propagated with Real-Time TDDFT},
  year          = {2026},
  eprint        = {2610.41686},
  archiveprefix = {arXiv},
  primaryclass  = {physics.chem-ph},
  doi           = {10.48550/arXiv.2610.41686},
  url           = {https://arxiv.org/abs/2610.41686}
}
```

## Contact

For questions or issues, please contact **Ruiyi Zhou** at ETH Zurich:
[ruiyi.zhou@phys.chem.ethz.ch](mailto:ruiyi.zhou@phys.chem.ethz.ch).
