# Paper

`main.tex` builds the paper. `figures/make_figures.py` draws the eight figures from the numbers in
`../RESULTS.md` and the prediction files in `data/`.

```bash
python figures/make_figures.py     # needs matplotlib
tectonic main.tex                  # or pdflatex + bibtex-free build
```

`arxiv.sty` is vendored from kourgeorge/arxiv-style (MIT) so the build does not depend on a TeX
distribution shipping it.

`data/` holds the held-out predictions pulled from `kspviswaphd/anamika-corpus`, so the per-label
figure and the tagger baselines can be recomputed without a GPU.

Every number in `main.tex` comes from an entry in `../RESULTS.md`. If a number is not there, it is
not in the paper.
