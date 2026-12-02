# Reproducing the results

Seven single-file Rust engines, no external crates, no build system beyond the compiler, and
no downloaded data. The E8 -> H3 point set is generated on the fly from the E6/D6 BFS.

## 1. Compile and run

```
for f in src/*.rs; do
  n=$(basename "$f" .rs)
  rustc -O "$f" -o "/tmp/$n"
  "/tmp/$n" > "/tmp/$n.log"
  python3 tools/compare_log_numbers.py "logs/$n.log" "/tmp/$n.log"
done
```

Each comparison should end with `numeric sequence identical (N tokens)`. All seven build
at 0 error / 0 warning.

| engine | wall clock |
| --- | --- |
| e8_phase8_gravitational_waves | ~1.5 s |
| e8_phase8_m2_kroner_calabi | ~2.6 s |
| e8_phase8_m3_three_messenger | ~5 s |
| e8_phase8_m4_chiral_gw_and_ligo | ~2.2 s |
| e8_phase8_2_m1_nonlinear_regge_bianchi | ~0.8 s |
| e8_phase8_2_m2_gw_self_gravity | ~2.6 s |
| e8_phase9b_m2_planck_horizon_echoes | ~26 s |

## 2. Optional flags

`8.1 m3` carries the Paper 3A Task 1 probe:

```
./e8_phase8_m3_three_messenger --s2-ylm-probe               # 1,024-direction spin-2 spectrum
./e8_phase8_m3_three_messenger --s2-ylm-probe --s2-shuffle 3 # a different pulling order
./e8_phase8_m3_three_messenger --s2-large-vol               # 1727-vertex safe core
```

Without a flag the default output is byte-identical to the shipped log.

`9B-m2` carries Task 2:

```
./e8_phase9b_m2_planck_horizon_echoes --physical-cavity
```

This prints the Regge-Wheeler unitarity audit, the time-domain impedance ladder, the four
horizon models against the GW250114 bound, and the KS-2 echo-delay table.

## 3. Verifying the numbers

`tools/compare_log_numbers.py OLD NEW` extracts every numeric token from two logs and compares
them position by position.

`tools/scan_cjk.py` checks that no engine output line still carries CJK text.

## 4. Comparing floating point across machines

**The shipped logs are bit-exact on the reference machine (macOS).** Re-running an engine there
reproduces its log digit for digit. They are **not** bit-identical on Linux, and the mechanisms
are documented rather than papered over:

| # | mechanism | example | rule |
| --- | --- | --- | --- |
| 1 | machine-precision residuals | `2.44e-15` vs `2.90e-15` | both below `1e-12` **and** the column header names something that should be zero |
| 2 | ratio with a machine-zero denominator | a table cell printed as `0.00000%` | row contains `0.00000%`, token is a multiplier, both values `> 1e6`, agreement to 1% |
| 3 | logarithm of a machine zero | `ln(1.975e-13) = -29.253` | relative tolerance 0.5% |
| 4 | value printed to few decimals, rounding boundary | `0.06` vs `0.05` | rounding intervals overlap **and** values agree to 20% |
| 5 | a column over a degenerate subspace | a per-vector participation ratio | excluded by column name, everything else on the row stays strict |

This engine collection has one further case. **`9B-m2` runs a Monte Carlo** and calls
`sin`/`cos`/`exp`/`ln` many times; glibc and Apple's libm differ in the last ULP, which flips
Metropolis decisions and sends the chain down a different trajectory. Its values are therefore
not compared across platforms at all -- the shipped log is the sample the manuscript quotes, and
the statistical design (20-seed ensembles with jackknife errors) accounts for it.

## 5. What is NOT reproduced here

The engines are classical lattice calculations. There is no quantisation, no perturbation
theory beyond second order in the metric, and no claim of a continuum limit in the lattice
spacing. The Paper 2 companion suite is a separate artifact with its own DOI.
