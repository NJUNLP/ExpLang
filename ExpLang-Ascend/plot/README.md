# plot/

Scripts used for the paper figures. They are kept for reference; none of them is
part of the training or evaluation pipeline.

| script | input | output |
|---|---|---|
| `entropy.py` | `plot/results/entropy_rl.csv` (columns `Step,Controlled,Ours`) | `plot/results/entropy_plot.pdf` |
| `language-rates.py` | `plot/results/language_rates/{math-500,aime25,olymmath}.csv` (column `stage` + one column per language with selection rates in %) | `plot/results/language_selection_trends.pdf` |
| `potential.py` | data hard-coded in the file (Table 1 of the paper) | `plot/results/combined_plots.png` |
| `win-tie-lose.py` | data hard-coded in the file (Figure 4 of the paper) | `plot/results/win-tie-lose-main.pdf` |

Notes:

- Run them from the repository root with the environment's interpreter:
  `$V/bin/python plot/entropy.py`; `plot/results/` is created automatically and is git-ignored.
- `matplotlib` is **not** installed by `requirements.txt` (it is listed there as a commented-out
  optional line): `$V/bin/python -m pip install matplotlib` before running these scripts.
- `entropy.py` and `language-rates.py` need CSV exports that are not shipped
  (they are derived from the training logs). `potential.py` and
  `win-tie-lose.py` need no external file.
- Upstream shipped `assets/Times New Roman.ttf` for the figures. It is a
  commercial Monotype/Microsoft font, so it is **not** redistributed here any
  more: the scripts fall back to a generic serif face when the file is absent.
  To reproduce the exact original figures, restore the font from upstream
  (`git show 117d4c1:"assets/Times New Roman.ttf" > "assets/Times New Roman.ttf"`)
  and make sure your licence covers it.
