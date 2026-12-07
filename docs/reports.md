# Creating numerical-experiment reports

[README](../README.md) · [Algorithm settings](algos.md) · [Running experiments](usage.md) · [Reading the graphs](reading-the-graphs.md)

## Generate and rebuild a benchmark report

`suite` and `matched-lq` make reports automatically after training. To make a
report again from saved data, without new training, use `report`:

```sh
python scripts/run.py report results/all_algorithms
# For the nonlinear suite:
python scripts/run.py report results/nonlinear_suite
```

These paths are the experiments of the [usage guide](usage.md). Each report has
these files:

```text
<experiment>/benchmark_report/
  index.html                 # links to each fixed problem
  benchmark.tex              # complete LaTeX draft
  manifest.json              # report provenance
  <problem>/
    index.html               # figures and summary table
    report.json              # statistics and run metadata
    report.tex               # LaTeX section included by benchmark.tex
    single_seed.png/.pdf
    seeds_and_mean.png/.pdf
    mean_learning_curve.png/.pdf
    seed_averaging.png/.pdf
```

The `.png/.pdf` notation means that each figure is in the two formats. The four
figures show:

- One seed, selected before the experiment.
- All seeds and their mean.
- The mean of each algorithm.
- The average across seeds at one fixed checkpoint.

The HTML and the LaTeX keep each problem separate.

To keep a separate version of a report, give a report directory:

```sh
python scripts/run.py report results/all_algorithms --out results/report_draft
```

## Algorithm configuration in reports

[Algorithm settings](algos.md) gives the current defaults. For an existing report,
use the saved configuration, not the current defaults:

- `meta.json` contains the run configuration.
- `report.json` contains the training configuration.

A new report reads the saved arrays. It does not change network sizes, train
policies again, or update historical implementations.

When you describe a run, record these items:

- Architecture, and actor and critic counts
- Learning settings and profile overrides
- Precision and `implementation_version`
- The discount of the problem

A seed batch contains independent models. Its size is not the replay batch size.
It is also not the number of actors in one agent. If two runs have a different
architecture or different training settings, identify them as separate
configurations.

For a fixed `compare-all` directory, `python scripts/run.py report ROOT` makes the
grouped LQR and NLQR report again under `ROOT/report/`. Each input suite keeps its
manifest and raw runs. Before `resume` uses completed batches again, it makes sure
that their configuration is compatible. See
[saved results](usage.md#saved-results-and-reruns).

## LaTeX and PDF output

Install `latexmk` and a TeX distribution with `pdflatex`. The distribution must
include the `geometry`, `graphicx`, `hyperref` and `bookmark` packages.

From the repository root, the report pipeline compiles `benchmark.tex` into
`benchmark.pdf` automatically. It keeps the build files and `build.log` in
`.build/report/`. Some problems can occur:

- If the TeX tools are not installed, the pipeline keeps the `.tex` sources and
  the HTML, and it shows a warning.
- If compilation fails, the pipeline keeps the sources and shows the path of the
  build log. Correct the error, then do `main.py report` again. You do not have to
  train again.

To build manually, you must have a Unix-like environment with Bash, `realpath` and
`flock`. Then do this command:

```sh
bash scripts/build-latex.sh results/all_algorithms/benchmark_report/benchmark.tex
```

The helper does all the necessary LaTeX passes. It keeps the intermediate files in
`benchmark_report/.build/manual/`. Then it writes the completed
`benchmark_report/benchmark.pdf`. Manual builds stay separate from the continuous
compiler of your editor. The `report` command also compiles the PDF automatically.

The generator writes absolute paths in the per-problem `.tex` files and figure
PDFs. To make a portable draft, keep the LaTeX sources and their figures together,
and change the absolute paths to relative paths. If you move the raw results to a
different location or computer, do `report` again before you compile. This
changes the paths to the new location.

## Turn the generated draft into an experiment write-up

The generated draft gives the setup, the tables and the figures. Before you give
it to colleagues, add these items:

- The research question
- The selected budgets and variants
- Your observations and interpretation
- The limitations

Keep the training seeds separate from the planner evaluation streams. Identify the
exact problem and its reference cost.

A new `report` run writes over the generated report sources. Before you do
`report` again, keep your changes in a separate `.tex` file or in a copy of the
report directory. For example, use `notes/numerical-experiments/<experiment>/`.
A copied draft must have valid paths to its figures and included files. Keep the
raw arrays and the metadata with each report that you share. Then other people can
make the figures again.

## Reports from individual runs

The quick-start `crude` command uses the fixed-run report path. It writes PNG and
PDF figures, `summary.json` and `summary.md` in its `report/` directory. It does
not write `benchmark.tex`.

To make this type of report again, use the run directories that `run` shows, or
the algorithm subdirectories that `crude` makes. Replace the paths in this command:

```sh
python scripts/run.py report "path/to/monte_carlo_run" "path/to/ppo_run" \
  --out results/fixed_problem_report
```

These paths are examples, not real directory names. All inputs must use the same
problem, the same parameters and the same discount. For the automatic LaTeX
workflow, use `suite` or `matched-lq`. You can also include these figure PDFs in a
`.tex` report that you write yourself.

## Presentation slides

The `presentation` command builds a Beamer slide deck. It makes these files from
one `.tex` source:

- A PDF of the slides.
- A PowerPoint file (`.pptx`) with one image for each slide. The PowerPoint looks
  the same as the PDF, but you cannot edit its text.

```sh
uv run --extra slides main.py presentation
uv run --extra slides main.py presentation path/to/deck.tex --out output/deck
```

Without a path, the command builds `presentation/final-presentation.tex`. The output
goes to `output/<deck name>/`, with the build files in `.build/`. The `slides`
extra installs `python-pptx`. You must also have `latexmk` and `pdftoppm`. To
change the image resolution of the PowerPoint, use `--dpi` (default 200).

Edit only the `.tex` source. The command makes the PDF and the PowerPoint again
each time.

## Historical bounded-comparison report

The historical comparison has a separate pipeline for that one experiment. Its
`ppo` method is the original bounded linear PPO implementation. It is not the
current `ppo` alias, which means neural PPO. For training commands and pinned
dependencies, see the
[reproduction instructions](../experiments/lq-comparison-README.md) and the
[locked protocol](../experiments/lq-comparison-protocol.md).

When the two full runs and the two ablations are at their canonical paths, do these
commands:

```sh
uv run --extra lq python -m experiments.analyze_lq_comparison
uv run --extra lq python -m experiments.report_lq_comparison
bash scripts/build-latex.sh output/latex/ppo-tdmpc2-lq-comparison/main.tex
```

These commands use the current project environment. To use the original measured
software versions, run the Python modules in the separately pinned reproduction
environment. The linked instructions describe that environment.

The analysis reads these inputs:

- `results/lq_comparison/{ppo,td}/`: 40 seeds for each method, one million
  interactions, and a checkpoint every 50,000 steps.
- `results/lq_fast_ablation/td/` and `results/lq_structure_ablation/td/`.
- The saved TD weights.

It writes figures, `summary.json` and `checkpoint-summary.csv` in
`output/latex/ppo-tdmpc2-lq-comparison/`. The report module reads that summary and
writes `report.md` and `main.tex`. Its text is specific to this historical
experiment. For new configurations, use the shared benchmark report.

The build helper writes `main.pdf` in the same directory as `main.tex`. It does not
update the archived `output/pdf/ppo-tdmpc2-lq-comparison.pdf`.

To import the historical raw comparison into the common report format, do this
command:

```sh
python scripts/run.py report results/lq_comparison
```

This command writes the converted data and reports in
`results/lq_comparison/unified/`.

## Compile an existing numerical-experiment write-up

The same helper can compile any existing `.tex` document. For example:

```sh
bash scripts/build-latex.sh \
  notes/numerical-experiments/first-ppo-lqr-baseline/first-ppo-lqr-baseline-test.tex
```

The completed PDF is in the same directory as its source. This command compiles the
existing write-up and its figures. It does not run training again, and it does not
change the scientific text.
