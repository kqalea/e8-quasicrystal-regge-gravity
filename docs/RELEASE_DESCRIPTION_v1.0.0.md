# Paper 3A v1.0.0 — Discrete Regge Gravity on a 3D E8 → H3 Icosahedral Quasicrystal

Reproducibility artifact for *Conforming Regge Gravity, Spin-2 Isotropy, and Near-Horizon Echo Screening on a Three-Dimensional E8 → H3 Quasicrystal*.

## What this is

Seven single-file Rust engines, no external crates, no build system beyond `rustc -O`, that construct a 3D E8 → H3 icosahedral quasicrystal Regge complex and test discrete gravity on it. Everything the manuscript quotes comes out of these programs.

| engine | what it does | runtime |
| --- | --- | --- |
| 8.1 m1 | linear Regge polarisation degeneracy, I_h vs O_h point sets, Y_6 diagnostics | 1.5 s |
| 8.1 m2 | discrete Regge-Kroner-Calabi Bianchi identity and DeWitt ghost removal | 2.6 s |
| 8.1 m3 | conforming P1 -> Regge three-messenger light cone, 1024-direction spin-2 probe | 5 s |
| 8.1 m4 | chiral gravitational waves, Faraday fidelity, LIGO/LISA/ET predictions | 2.2 s |
| 8.2 m1 | nonlinear Schlaefli identity, finite-amplitude diffeomorphism, strong-field ceiling | 0.8 s |
| 8.2 m2 | gravity generating gravity: self-generated 1/r^2 well, GW lensing, two-wave collisions | 2.6 s |
| 9B-m2 | horizon echoes, four microscopic models vs the GW250114 bound, dispersive PG scattering | 26 s |

All seven build at **0 error / 0 warning**.

## Headline results

| quantity | value |
| --- | --- |
| E8 point-set quadrupole norm | 4.7e-17 (machine zero) |
| E8 polytopal DEC edge quadrupole | 5.9e-17 (machine zero) |
| E8 **pulled Regge** edge quadrupole | 6.6e-3 |
| spherically-averaged suppression, 302 core vertices | 7.45x (range 4.79-9.63 over 8 pulling orders) |
| spherically-averaged suppression, 1727 core vertices | 17.2 +- 1.7x |
| convergence exponent of the spurious A_2 | alpha = 0.5342 +- 0.2261 (N^(-1/2) predicts 0.5) |
| A_4(Z^3)/A_4(E8) at 2717 vertices | 24.4x |
| ensemble-averaged A_2 at R_safe = 7.5 | 4.15e-5 (vs single-seed median 1.92e-4) |
| v_2(0) as the volume grows | 0.989833 -> 0.992925 -> 0.997061 |
| Regge-Wheeler scattering unitarity residual | 1.5e-9 |
| time-domain impedance ladder | max abs err 3.2e-3 |
| static hard wall vs R_s < 0.059 | 1.0000 (16.9x above) -> **excluded** |
| undissipated E8 band edge | 1.0000 (16.9x above) -> **excluded** |
| Boltzmann thermal membrane, Schwarzschild | 0.009134 -> survives |
| Boltzmann thermal membrane, Kerr chi=0.68 | 0.136012 -> excluded at gamma_B = 1 |
| free-falling PG E8 horizon | 0 exactly -> survives |
| GW250114 echo delay, detector frame | 294.19-293.94 ms (f = 3.40 Hz) |
| GW231123 vs 8.1 m4 | 1639.5 ms vs 1639.47 ms (+0.005%) |

## The honest part

**The icosahedral symmetry is exact only for the polytopal complex.** The E8 point set and its Voronoi-DEC complex are I_h symmetric to machine precision, but the Regge operator needs the coplanar 3-cells subdivided into tetrahedra, and the pulling triangulation picks anchors by vertex index. That breaks I_h by fourteen orders of magnitude on the edge set, injecting a spurious A_2 of order 2e-4.

The artifact is a random walk over polytopes, so it converges: five volumes from 303 to 2717 core vertices give alpha = 0.5342 +- 0.2261, and the non-monotonic point at R_safe = 5.5 is plotted rather than smoothed away. **Two volumes could only hint at N^(-1/2); five confirm it.**

**Three engines do not return a clean PASS, and that is deliberate:**

| engine | verdict | what it is |
| --- | --- | --- |
| 8.1 m1 | CHECK | the 2.373% C2-axis splitting is Y_6 != 0, intrinsic to a five-design (five-fold axis is exactly 0.000%) |
| 8.1 m4 | PARTIAL PASS | P1 rolls off 12.93% across a 4x change in k^2, and GW/EM is 2.01519 against 2.000 (0.76%) |
| 8.2 m1 | PARTIAL PASS | Regge/GR is 0.91052 at k0 = 0.70 and still 1.03458 after extrapolating, a 3.5% residual |

None of these thresholds was relaxed.

## Reproducing

`@
for f in src/*.rs; do
  n=$(basename "$f" .rs)
  rustc -O "$f" -o "/tmp/$n"
  "/tmp/$n" > "/tmp/$n.log"
  python3 tools/compare_log_numbers.py "logs/$n.log" "/tmp/$n.log"
done
`@

The shipped logs are bit-exact on the reference machine (macOS). They are not bit-identical on Linux, and the mechanisms are documented in REPRODUCE.md rather than papered over: machine-precision residuals, ratios with a machine-zero denominator, logarithms of machine zeros, rounding boundaries, and basis-dependent columns over degenerate subspaces. The comparator takes an explicit tolerance ladder for each.

9B-m2 calls sin/cos/exp/ln heavily; glibc and Apple's libm differ in the last ULP, which flips decisions in the time-domain integration. It is therefore **run but not compared** in CI.

## Contents

`@
src/      seven engines, single file each, std only
tools/    the number comparator and the CJK scanner
logs/     twelve complete logs plus the analysis runs
paper/    manuscript PDF and five pure-pgfplots figures
README.md, REPRODUCE.md, CITATION.cff, LICENSE
`@

## License

Code is MIT; manuscript, figures and logs are CC BY 4.0.

## Companion artifact

Paper 2 quasicrystal lattice field theory suite: [10.5281/zenodo.24734895](https://doi.org/10.5281/zenodo.24734895).
