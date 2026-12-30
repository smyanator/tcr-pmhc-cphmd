# A constant-pH molecular dynamics protocol for resolving per-site protonation change at a TCR–pMHC interface

Isothermal titration calorimetry gives the net number of protons exchanged when
two molecules bind, but not which residues exchanged them. This repository holds
a manuscript and the code behind it, which put 29 ionizable sites of the A6 T
cell receptor bound to Tax/HLA-A\*02:01 under constant-pH λ-dynamics and split
the measured net linkage into per-site contributions.

Status: in preparation for submission to the
[Living Journal of Computational Molecular Science](https://livecomsjournal.org)
as a Lessons Learned article. Not yet submitted, and not peer reviewed. The
journal will not review a submission without first approving the one-page
presubmission letter in `submission/`, which is with the section editor. A
preprint is planned in the meantime; `submission/preprint_submission_guide.md`
records which server and why.

## List of Authors

- Smyan Reddy, Lambert High School, Suwanee, GA, USA
- Jinto Fong, Lambert High School, Suwanee, GA, USA

## List of Contributors

None yet. If you open an issue or send a pull request that changes the paper,
your name goes here and in the acknowledgments.

## Paper writing as code development

This paper is being developed as a living document, open to changes from the
community. You can read more about the concept of writing a paper in the same
way one would write software code in the essay
["Paper writing as code development"](https://livecomsjournal.github.io/about/paper_code/).
If you have comments or suggestions, we welcome them! Please
[submit them as issues](https://guides.github.com/features/issues/) to this
GitHub repository so they can be recorded and given credit for the
contribution. Specific changes can be proposed
[via pull requests](https://help.github.com/articles/about-pull-requests/).

## List of Released Versions

- v0.1: in preparation. Not submitted.

## Changelog

- 30 December 2026: first commit. Manuscript moved into the LiveCoMS
  `lessons` class, references converted to BibTeX, figures and the data behind
  them added, analysis and throughput scripts added, simulation inputs added,
  presubmission letter and preprint submission guide added.

## What is here

```
paper/            manuscript source, class file, bibliography style, figures
inputs/           GROMACS .mdp files for both pH conditions
scripts/analysis/ protonation, linkage, convergence and charge-regulation analysis
scripts/figures/  builds both manuscript figures from the CSVs in data/
scripts/throughput/ GPU benchmarking and the OpenMP thread sweep
data/figures/     one CSV per figure panel, so every figure can be rebuilt
submission/       presubmission letter, and the preprint submission guide
```

## Building the manuscript

The LiveCoMS class needs XeLaTeX or LuaLaTeX. From `paper/`:

```
latexmk -xelatex -bibtex tcr-pmhc-cphmd.tex
```

`livecoms.cls` and `vancouver-livecoms.bst` are copied unchanged from
[livecomsjournal/article_templates](https://github.com/livecomsjournal/article_templates)
and are licensed CC BY 4.0 by the journal.

## Rebuilding the figures

Both figures read the CSVs in `data/figures/` and write into `paper/figures/`.
No number is typed into either figure by hand.

```
python scripts/figures/make_figures.py
```

The script needs `matplotlib` and the `pubstyle` helper named at the top of the
file. `paper/figures/FIGURE_NOTES.md` records what each panel plots, the colour
mapping, and two things a reader cannot see in the rendered figure: panel A of
the reproducibility figure shows the first and last readable sample of each
replicate rather than continuous coverage, and the 32-thread point was stopped
by hand after 75 minutes.

## Simulation inputs

`inputs/` holds the energy minimization, NVT and NPT equilibration, and
production `.mdp` files for both pH conditions. One constraint matters more than
the rest: in this fork `lambda-dynamics-simulation-ph` must equal
`lambda-dynamics-group-type3-state-1-reference-pka`. A run with the two set
differently finishes without complaint and produces numbers that mean nothing.
Both files here satisfy it (6.5 and 6.5, 7.4 and 7.4), and the run scripts
refuse to start when they differ.

Simulations used the GROMACS constant-pH fork at commit `28807b1`
(2021-beta1-dev, 9 April 2025), from
<https://gitlab.com/gromacs-constantph/constantph>. The `cphmd` module is not in
upstream GROMACS or in the Homebrew build.

## Licensing

The manuscript, its figures, and the journal class files are licensed
[CC BY 4.0](LICENSE). The scripts are licensed [MIT](LICENSE-CODE).

## Trajectories

The trajectories themselves are about 26 GB and are not in this repository.
Starting coordinates come from the RCSB Protein Data Bank under accession code
1AO7; the two unbound systems are built from it by deleting chains, so that the
bound and unbound states share coordinates, parameters and preparation history.
