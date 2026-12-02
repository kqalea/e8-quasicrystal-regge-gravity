# e8-quasicrystal-regge-gravity

Seven dependency-free Rust engines that build a 3D **E8 -> H3 icosahedral quasicrystal**
Regge complex and test discrete gravity on it: linear and nonlinear Regge curvature,
DeWitt conformal-ghost removal, a 1,024-direction spherically-averaged spin-2 anisotropy
spectrum, and four microscopic horizon models confronted with the GW250114 echo bound.

This is the reproducibility artifact for *Discrete Regge Gravity on an E8 -> H3 Icosahedral
Quasicrystal* (manuscript in `paper/`, in preparation).

## Why a quasicrystal for gravity

Crystallographic restriction forbids any periodic 3D lattice from having a point group larger
than cubic `O_h`. `O_h` has 4-fold axes, so a cubic lattice must break rotational isotropy at
`l = 4` in every channel, including spin-2. An E8-derived quasicrystal's icosahedral local
order is a spherical five-design, so that channel is removed by the symmetry group.

That claim needs care, and this repository is largely about supplying it honestly.

## What is here

```
src/      seven engines, zero external crates
tools/    the number comparator and the CJK scanner
logs/     seven complete logs plus the analysis runs and two triage documents
paper/    manuscript (in preparation)
```

### The seven engines

| engine | what it does | wall clock |
| --- | --- | --- |
| `8.1 m1` | linear Regge polarisation degeneracy on I_h vs O_h point sets, Y_6 diagnostics | ~1.5 s |
| `8.1 m2` | discrete Regge-Kroner-Calabi Bianchi identity and DeWitt ghost removal | ~2.6 s |
| `8.1 m3` | conforming P1->Regge three-messenger common light cone, spin-2 anisotropy probe | ~5 s |
| `8.1 m4` | chiral gravitational waves, Faraday fidelity, LIGO/LISA/ET predictions | ~2.2 s |
| `8.2 m1` | nonlinear Schlaefli identity, finite-amplitude diffeomorphism, strong-field criticality | ~0.8 s |
| `8.2 m2` | gravity generating gravity: self-generated 1/r^2 well, GW lensing, two-wave collisions | ~2.6 s |
| `9B-m2` | horizon echoes, physical cavity vs the GW250114 bound | ~26 s |

Every engine is a single `.rs` file using only `std`. Compile with `rustc -O src/<engine>.rs -o <engine>`.
All seven build at **0 error / 0 warning**.

## Headline numbers

| quantity | value | source |
| --- | --- | --- |
| E8 point-set quadrupole norm | `4.7e-17` (machine zero) | `P3A-T1` quadrupole audit |
| E8 polytopal DEC edge quadrupole | `5.9e-17` (machine zero) | same |
| E8 **pulled Regge** edge quadrupole | `6.6e-3` | same |
| spherically-averaged suppression, small core (302 verts) | `7.45x` (range 4.79-9.63 over 8 pulling orders) | `paper3a_t1_pulling_seedscan` |
| spherically-averaged suppression, large core (1727 verts) | `17.2 +- 1.7x` | `paper3a_t1_largevol` |
| Regge-Wheeler scattering unitarity residual | `1.5e-9` | `paper3a_t2_physical_cavity` |
| time-domain impedance ladder | `max abs err 3.2e-3` | same |
| static hard wall vs `|R_s| < 0.059` | `1.0000` (16.9x above) -> excluded | same |
| undissipated E8 band edge | `1.0000` (16.9x above) -> excluded | same |
| Boltzmann thermal membrane, Schwarzschild | `0.009134` -> survives | same |
| Boltzmann thermal membrane, Kerr chi=0.68 | `0.1360` -> excluded at gamma_B = 1 | same |
| free-falling PG E8 horizon | `0` exactly -> survives | same |
| GW250114 echo delay, detector frame | `294.19-293.94 ms` (`f = 3.40` Hz) | same |

## The honest part

**The icosahedral symmetry is exact only for the polytopal complex.** The E8 point set and its
Voronoi-DEC complex are I_h symmetric to machine precision, but the Regge operator needs the
coplanar 3-cells subdivided into tetrahedra, and the pulling triangulation picks anchors by
vertex index. That breaks I_h by fourteen orders of magnitude on the edge set, which injects a
spurious `A_2` of order `2e-4` into the spin-2 spectrum.

The artifact is a random walk over polytopes, so it converges: going from 302 to 1727 core
vertices shrinks the `A_2` median by 3.7x against the 2.4x predicted by `N^{-1/2}`, and narrows
the ratio distribution from 2.01x to 1.26x. Both volumes are quoted in the paper.

**Three engines do not return a clean PASS, and that is deliberate:**

| engine | verdict | what it is |
| --- | --- | --- |
| `8.1 m1` | CHECK | the 2.373% C2-axis splitting is `Y_6 != 0`, intrinsic to a five-design (the five-fold axis is exactly 0.000%) |
| `8.1 m4` | PARTIAL PASS | `P_1` rolls off 12.93% across a 4x change in `k^2` (UV, as expected) and the GW/EM ratio is 2.01519 against 2.000 (0.76%) |
| `8.2 m1` | PARTIAL PASS | Regge/GR is 0.91052 at `k_0 = 0.70` and still 1.03458 after extrapolating `k_{\rm eff}^2 -> 0`, a 3.5% `O(k^2a^2)` residual |

None of these thresholds was relaxed. All three are disclosed in their own section of the
paper, which is more persuasive than hiding them.

## Reproducing

See `REPRODUCE.md`. Short version: `rustc -O` each engine, run it, and pass the output and the
shipped log to `tools/compare_log_numbers.py`.

Note the cross-platform caveat: the shipped logs are bit-exact on the reference machine, and a
different compiler or CPU can move the last digit of a double-precision cancellation. The
comparator therefore has a documented tolerance ladder rather than a blanket threshold.

## Citation and license

Code is MIT; manuscript, figures and logs are CC BY 4.0. See `CITATION.cff` and `LICENSE`.

Archived on Zenodo: [10.5281/zenodo.24750508](https://doi.org/10.5281/zenodo.24750508)
(concept DOI, which always resolves to the latest version).

Companion artifact: the Paper 2 quasicrystal lattice field theory suite, DOI
[10.5281/zenodo.24734895](https://doi.org/10.5281/zenodo.24734895).
