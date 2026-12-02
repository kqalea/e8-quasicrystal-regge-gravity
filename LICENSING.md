# Licensing

This repository is **dual-licensed**. The license depends on which part you use.

## Summary

| Path | What it is | License |
|---|---|---|
| `src/` | the seven engines | **MIT** |
| `paper/paper_3a.tex, paper/paper_3a.pdf` | the manuscript | **CC BY 4.0** |
| `paper/figs/` | figures (pgfplots sources) | **CC BY 4.0** |
| `logs/` | run logs | **CC BY 4.0** |
| `README.md, REPRODUCE.md` | documentation | **CC BY 4.0** |

- Full MIT text: [`LICENSE`](LICENSE)
- Full CC BY 4.0 legal code: [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt)

## Why this split

Software under MIT is the norm in this field and keeps the reproducibility artifact
practical. The manuscript and the logs are the scientific claim itself, so they carry the
attribution requirement of CC BY 4.0.

Tools such as `tools/compare_log_numbers.py` are covered by MIT because they are software
infrastructure rather than results.

In short: the code should be usable and forkable without friction, while the written argument
and the numbers it rests on should carry attribution.
