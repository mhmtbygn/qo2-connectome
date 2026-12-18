# QO2: orbital-weighted Fock matrix prediction

Code, data splits and results for the article "Orbital weighting separates Fock matrix and density errors in Hartree–Fock prediction".

QO2 predicts the converged restricted Hartree–Fock (RHF) operator from the first two Fock builds of a calculation. It fits two spectral blocks and one orbital rotation over a 44-term signed block-motif dictionary, with a generator loss that weights each occupied–virtual rotation by 1 + λ(εa − εi)².

## Layout

All scripts live in the repository root and read and write the result folders relative to it.

| Path | Content |
|---|---|
| `qo2_*.py`, `omni.py`, `legacy_dictionary.py`, `sector.py` | Model, dictionary, fitting, selection, evaluation, physical diagnostics, SCF and solver experiments |
| `qo2_manifest.json` | Development (3,921) and test (QM9-8, QM9-9, QM7, Legacy-8) identifiers, drawn before any fit |
| `exclusion/` | QM9 molecules flagged for inconsistent connectivity |
| `cache/`, `small.json`, `extra.json`, `large.json` | Matrices of the 850 cached molecules (600 predecessor training, 150 Legacy-8, 100 larger) |
| `qo2_results/` | Main results: per-molecule test metrics, physical diagnostics, SCF runs, attributions, tables |
| `validation/` | def2-SVP pilot, B3LYP transfer, held-out gap corrections, matched networks, solver screen and timing |
| `final_results/`, `omni_results/`, `results/` | Calibration, rank and SVD checks; in-house predecessor (Omni-44) results |
| `revision/` | Analyses added during revision: notebook of every analysis cell with its output, scripts and outputs (five-seed networks, converged Newton recomputation, Frobenius errors, signed attributions, formula-cluster intervals) |
| `test_*.py` | Unit and regression tests |

## Installation

Python 3.12 on Linux.

    python -m pip install -r requirements_qo2.txt        # main study
    python -m pip install -r requirements_followup.txt   # validation stage and networks (adds PyTorch CPU, e3nn, ASE)

## Checks

    bash run_followup.sh check        # runs the test suite on the bundled data

## Reproducing the study

Download the public archives and place them in one directory:

- QM9: `dsgdb9nsd.xyz.tar.bz2` from https://doi.org/10.6084/m9.figshare.978904 (MD5 ad1ebd51ee7f5b3a6e32e974e5d54012)
- QM7: `qm7.mat` from http://quantum-machine.org/data/qm7.mat (MD5 2aea1a6ac88793faeafcd61a2491f059)

Main study (about 2 h on two cores):

    bash run_qo2.sh WORKDIR       # expects the archives in ./upload

Validation stage:

    bash run_followup.sh references /absolute/path/to/archives 4
    bash run_followup.sh validation

`get_qh.py` fetches three files of QHNet from https://github.com/divelab/AIRS at revision 594e8bad8cd0b24a207c818e09b39ccc0aebcd4d and checks their hashes. Those files remain under their original licence. CPU timings depend on the machine and change the timing tables when recomputed.

## Results behind the article

| Article object | Files |
|---|---|
| Tables 3–5, Figure 3–4 | `qo2_results/val_agg.csv`, `pareto_t9.csv`, `test_metrics.csv.gz`, `summary_main.csv`, `revision/outputs/fig4_formula_ci.csv` |
| Table 6 | `qo2_results/paired_stats.csv` |
| Table 7, Figure 5 | `qo2_results/ablation.csv`, `learning_curve.csv` |
| Table 8, Figures 6–7 | `qo2_results/xai_*`, `gap_attribution_adaptive*`, `validation/connectome_edges.csv` |
| Table 9 | `qo2_results/physical_sto3g.csv.gz`, `certificates.csv` |
| Table 10 | `qo2_results/physical_sto3g.csv.gz`, `revision/outputs/newton_legacy8_summary.csv`, `revision/scripts/newton_rerun.py` |
| Tables 11–13, Figure 9 | `qo2_results/scf_*.csv`, `validation/solver_screen.csv`, `solver_held.csv`, `solver_summary.csv` |
| Table 14 | `validation/pred_def.csv`, `replay_def.csv` |
| Table 15 | `validation/network_all.csv`, `revision/outputs/nn_per_seed.csv`, `revision/outputs/nn/` |
| Supporting Tables S1–S21 | `revision/outputs/tables/`, `qo2_results/tables/`, `validation/` |

## Licence

MIT Licence (see `LICENSE`). The QHNet files fetched by `get_qh.py` are not part of this repository and remain under their upstream licence.
