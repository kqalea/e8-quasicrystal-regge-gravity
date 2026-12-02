# e8-quasicrystal-regge-gravity

[![CI](https://github.com/kqalea/e8-quasicrystal-regge-gravity/actions/workflows/ci.yml/badge.svg)](https://github.com/kqalea/e8-quasicrystal-regge-gravity/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24750508.svg)](https://doi.org/10.5281/zenodo.24750508)

Seven dependency-free Rust engines that build a 3D **E8 → H3 icosahedral quasicrystal** Regge
complex and test discrete gravity on it: linear and nonlinear Regge curvature, DeWitt
harmonic-gauge stabilization of the conformal and longitudinal sectors, a
1,024-direction spherically-averaged spin-2 anisotropy spectrum,
and four microscopic horizon models confronted with the GW250114 echo bound.

Reproducibility artifact for *Conforming Regge Gravity, Spin-2 Isotropy, and Near-Horizon Echo
Screening on a Three-Dimensional E8 → H3 Quasicrystal* (manuscript in `paper/`).

**Archived on Zenodo:** [10.5281/zenodo.24750508](https://doi.org/10.5281/zenodo.24750508)
(concept DOI, which always resolves to the latest version).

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
logs/     twelve complete logs plus the analysis runs
paper/    manuscript PDF and five pure-pgfplots figures
```

### The seven engines

| engine | what it does | wall clock |
| --- | --- | --- |
| `8.1 m1` | linear Regge polarisation degeneracy on I_h vs O_h point sets, Y_6 diagnostics | ~1.5 s |
| `8.1 m2` | discrete Regge-Kroner-Calabi Bianchi identity and harmonic-gauge stabilization | ~2.6 s |
| `8.1 m3` | conforming P1->Regge three-messenger light cone, 1024-direction spin-2 probe | ~5 s |
| `8.1 m4` | chiral gravitational waves, Faraday fidelity, LIGO/LISA/ET predictions | ~2.2 s |
| `8.2 m1` | nonlinear Schlaefli identity, finite-amplitude diffeomorphism, strong-field ceiling | ~0.8 s |
| `8.2 m2` | gravity generating gravity: self-generated 1/r^2 well, GW lensing, two-wave collisions | ~2.6 s |
| `9B-m2` | horizon echoes, four microscopic models vs the GW250114 bound, dispersive PG scattering | ~26 s |

Every engine is a single `.rs` file using only `std`. Compile with `rustc -O src/<engine>.rs -o <engine>`.
All seven build at **0 error / 0 warning**.

## Headline numbers

| quantity | value | source |
| --- | --- | --- |
| E8 point-set quadrupole norm | `4.7e-17` (machine zero) | P3A-T1 quadrupole audit |
| E8 polytopal DEC edge quadrupole | `5.9e-17` (machine zero) | same |
| E8 **pulled Regge** edge quadrupole | `6.6e-3` | same |
| suppression ratio at 303 core vertices | `7.45x` (range 4.79-9.63 over 8 pulling orders) | `paper3a_t1_pulling_seedscan` |
| suppression ratio at 1727 core vertices | `17.2 +- 1.7x` | `paper3a_t1_largevol` |
| convergence exponent, five volumes | `alpha = 0.5342 +- 0.2261` (N^(-1/2) predicts 0.5) | `paper3a_t1_volscan` |
| A_4(Z^3)/A_4(E8) at 2717 vertices | `24.4x` | same |
| ensemble-averaged A_2 over 4 pulling seeds | `4.15e-5` vs single-seed `1.92e-4` (4.6x lower) | same |
| v_2(0) as the volume grows | `0.989833 -> 0.992925 -> 0.997061` | same |
| Regge-Wheeler scattering unitarity residual | `1.5e-9` | `paper3a_t2_physical_cavity` |
| time-domain impedance ladder | `max abs err 3.2e-3` | same |
| static hard wall vs the 0.059 bound | `1.0000` (16.9x above) -> **excluded** | same |
| undissipated E8 band edge | `1.0000` (16.9x above) -> **excluded** | same |
| Boltzmann thermal membrane, Schwarzschild | `0.009134` -> survives | same |
| Boltzmann thermal membrane, Kerr chi=0.68 | `0.136012` single-frequency; `0.452` full band; `0.0733` / `0.0544` Kerr transparent band | same |
| free-falling PG E8 horizon | no turning point; rescaled analogue, TD `< 0.019` upper bound | same |
| dispersive PG escape test | `2.46e-3` sub-luminal vs `6.46e-1` super-luminal (263x) | same |
| finfall late-time reflection | `1.91e-2` / `2.17e-2` vs hard-wall control `1.52e-1` (7.01x) | same |
| GW250114 echo delay, detector frame | `294.19-293.94 ms` (f = 3.40 Hz) | same |
| GW231123 vs 8.1 m4 | `1639.5 ms` vs `1639.47 ms` (+0.005%) | same |

## The honest part

**The icosahedral symmetry is exact only for the polytopal complex.** The E8 point set and its
Voronoi-DEC complex are I_h symmetric to machine precision, but the Regge operator needs the
coplanar 3-cells subdivided into tetrahedra, and the pulling triangulation picks anchors by
vertex index. That breaks I_h by fourteen orders of magnitude on the edge set, which injects a
spurious `A_2` of order `2e-4` into the spin-2 spectrum.

The artifact is a random walk over polytopes, so it converges. Five safe-core radii from 303 to
2717 vertices give `alpha = 0.5342 +- 0.2261` against the `N^(-1/2)` prediction of 0.5, and the
non-monotonic point at `R_safe = 5.5` is plotted rather than smoothed away. Averaging over four
pulling seeds at `R_safe = 7.5` drops `A_2` by a further 4.6x, which shows the pulling order is a
large part of the residual rather than a fixed geometric property.

**Three engines do not return a clean PASS, and that is deliberate:**

| engine | verdict | what it is |
| --- | --- | --- |
| `8.1 m1` | CHECK | the 2.373% C2-axis splitting is `Y_6 != 0`, intrinsic to a five-design (the five-fold axis is exactly 0.000%) |
| `8.1 m4` | PARTIAL PASS | `P_1` rolls off 12.93% across a 4x change in `k^2`, and GW/EM is 2.01519 against 2.000 (0.76%) |
| `8.2 m1` | PARTIAL PASS | Regge/GR is 0.91052 at `k_0 = 0.70` and still 1.03458 after extrapolating, a 3.5% residual |

None of these thresholds was relaxed. All three are disclosed in their own section of the paper,
which is more persuasive than hiding them.

**On the ghost language.** The engine removes the negative modes by fixing the conformal and longitudinal sectors at the continuum-exact coefficients (c_dD, c_tr) = (1, 1), which is harmonic-gauge stabilization of the hyperbolic evolution operator. It does not cure the Gibbons-Hawking conformal factor problem of the Euclidean path integral; that indeterminacy is exposed rather than removed.

**On the horizon models.** The single-frequency QNM proxy and the broadband weighting disagree
for Model 2b: the full-band integral gives 0.452, restricted to the Kerr transparent band it
gives 0.0733 and 0.0544, which straddle the 0.059 bound. That sensitivity is exactly why 2b is
reported as a screening approximation rather than a verdict.

## Reproducing

See `REPRODUCE.md`. Short version: `rustc -O` each engine, run it, and pass the output and the
shipped log to `tools/compare_log_numbers.py`.

Note the cross-platform caveat: the shipped logs are bit-exact on the reference machine, and a
different compiler or CPU can move the last digit of a double-precision cancellation. The
comparator therefore has a documented tolerance ladder rather than a blanket threshold. CI
compares six engines against the shipped logs on Linux; `9B-m2` is run but not compared because
its time-domain integration amplifies last-ULP differences in the platform `libm`.

## Citation and license

Code is MIT; manuscript, figures and logs are CC BY 4.0. See `CITATION.cff`, `LICENSE` and
`LICENSING.md`.

Companion artifact: the Paper 2 quasicrystal lattice field theory suite, DOI
[10.5281/zenodo.24734895](https://doi.org/10.5281/zenodo.24734895).
