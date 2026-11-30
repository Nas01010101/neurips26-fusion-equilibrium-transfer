<h1 align="center">TwinEq: Label-Free Tokamak Equilibria Across Machines</h1>

<p align="center">
  <a href="https://github.com/Nas01010101/neurips26-fusion-equilibrium-transfer/actions/workflows/ci.yml"><img src="https://github.com/Nas01010101/neurips26-fusion-equilibrium-transfer/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://fusion-equilibrium-challenge.sophelio.io/results/"><img src="https://img.shields.io/badge/NeurIPS%202026-Joint%203rd%20(Challenge%202)-b8255f" alt="NeurIPS 2026 Joint 3rd"></a>
  <a href="https://doi.org/10.5281/zenodo.24640999"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24640999-1a73e8" alt="Zenodo DOI"></a>
  <a href="#reproduce"><img src="https://img.shields.io/badge/Compute-CPU%20only%20(M4)-2e7d32" alt="CPU only M4"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Licence-MIT-5f6368" alt="MIT Licence"></a>
</p>

<p align="center">
  <b>0 MAST labels · CPU only (2 h 41 min on Apple M4) · G = 0.864053</b><br>
  Free-boundary Grad-Shafranov PDE + GBDT &amp; Ridge ML for zero-shot DIII-D to MAST transfer<br>
  <a href="mailto:anas.el-ghoudane@umontreal.ca">Anas Elghoudane</a> · Université de Montréal · team nas_2242 (solo)
</p>

<p align="center">
  <a href="docs/paper.pdf"><b>Technical report</b></a> ·
  <a href="https://nas01010101.github.io/neurips26-fusion-equilibrium-transfer/"><b>Project page</b></a> ·
  <a href="docs/METHODS.pdf"><b>Methods report</b></a> ·
  <a href="https://fusion-equilibrium-challenge.sophelio.io/results/"><b>Official results</b></a> ·
  <a href="#reproduce"><b>Reproduce</b></a>
</p>

<p align="center">
  <a href="docs/figures/twineq-transfer.mp4"><img src="docs/figures/twineq-transfer.gif" width="100%" alt="Blue and rose plasma rings evolve inside fixed coils. An arrow shows the model transfer from DIII-D to MAST."></a>
</p>

<p align="center"><sub>Blue shows plasma shapes reconstructed from measurements on DIII-D, a fusion experiment in San Diego, California. Pink shows the shapes TwinEq predicted on MAST, a fusion experiment in Culham, Oxfordshire. Moving highlights illustrate rotation around each plasma ring. Rendered in Blender from the data: EFIT flux contours of one DIII-D training shot and our predicted flux surfaces for MAST private test shot 0000, revolved about each machine axis. <a href="docs/figures/twineq-transfer.mp4">3D replay</a> · <a href="docs/figures/twineq-sections.mp4">Vertical cross-sections</a>.</sub></p>

## Abstract

A neural network that reconstructs a tokamak equilibrium is trained on the EFIT labels of the machine that it predicts. Challenge 2 of the [NeurIPS 2026 Fusion Equilibrium Challenge](https://fusion-equilibrium-challenge.sophelio.io/) (FusionEC-26, Codabench #17739) removes those labels: entries train on DIII-D and are scored on MAST, and no MAST equilibrium data may be used from any source.

This repository holds the code and weights of our entry. On MAST it solves the free-boundary Grad-Shafranov equation from the coil currents, the plasma current and the Thomson scattering profiles. Two models correct the solve: a closure for the current profile, fitted on DIII-D EFIT labels, and a correction learned from synthetic equilibria that the solver itself generates. The entry scored G = 0.864053 (MAST S = 0.743107), joint third in Challenge 2. It trains and runs on a laptop CPU.

## Method

For each EFIT time the entry predicts the poloidal flux $\psi$ on a $65 \times 65$ grid and the scalars $q_{95}$ and $\beta_N$. The challenge score is

$$S = 0.55\,R^2(\psi) + 0.15\,R^2(q_{95}, \beta_N) + 0.10\,(1 - D_\mathrm{LCFS}) + 0.20\,C, \qquad G = \frac{\max S_\mathrm{MAST}}{\max S_\mathrm{DIII\text{-}D}},$$

and $G$ is zero when $S_\mathrm{DIII\text{-}D} < 0.85$.

**MAST: physics first.** The pipeline has six stages. Stages 3 and 4 are the only ones fitted on labels, and those labels are from DIII-D.

1. **Vacuum flux** from the Green's functions of every coil conductor.
2. **Free-boundary solve.** A Picard iteration on the current density

   $$J = \left(\beta_0 \frac{R}{R_0} + (1-\beta_0)\frac{R_0}{R}\right)(1-\psi_N)^{\alpha},$$

   normalised to the measured $I_p$. $\beta_0$ is chosen per frame so that the outer plasma edge matches the edge seen in the Thomson density.
3. **Current-profile closure.** A gradient-boosted regressor predicts $\alpha$ per frame from Thomson and solver features. Its target is the $\alpha$ that best fits the EFIT current density on 1,500 DIII-D shots. The solve then runs again.
4. **Twin correction.** For each MAST frame the solver generates synthetic equilibria with randomised profile, shape, position, coil calibration and edge bias. A ridge model on 32 PCA modes learns the pipeline's mean error on them. The strength of the correction is one slope per mode, fitted on 300 DIII-D shots where the same generator can be scored against EFIT.
5. **Vertical shift** of at most 0.15 m, to the height where the net vertical coil force on the plasma is zero.
6. **Scalars.** $q_{95}$ is measured on the solved flux and $\beta_N$ comes from the Thomson pressure; both are smoothed over time.

**DIII-D: a ridge regression** from the shot inputs to 32 PCA coefficients of $\psi$ and to the two scalars, trained on 5,622 of the 7,041 shots of the public train split. $G$ divides by the DIII-D score, so the Finals pull $q_{95}$ and $\beta_N$ toward their training means, which lowers validation $S$ from 0.903 to 0.862.

**Choosing a pipeline without MAST labels.** Each MAST pipeline has a DIII-D analogue that is scored against EFIT on 300 train shots (the bench). A second check needs no labels: on 81 private MAST shots it measures how closely the predicted flux follows the Thomson electron temperature along the midplane. It served as a veto.

Every step, constant and data-use disclosure is in the [methods report](docs/METHODS.pdf) ([LaTeX source](docs/report/methods.tex)) and the [technical report](docs/paper.pdf) (12 pages).

## Visuals

<p align="center"><a href="docs/figures/twineq-sections.mp4"><img src="docs/figures/twineq-sections.gif" width="95%" alt="Blue DIII-D and rose MAST magnetic flux contours through a vertical slice of each tokamak on a shared metre scale."></a></p>
<p align="center"><sub>Vertical cross-sections of the same discharges. The contours connect points of equal magnetic flux. The outermost curve marks the plasma boundary.</sub></p>

<table>
<tr>
<td width="50%" align="center"><img src="docs/figures/readme/plasma_shot.gif" width="90%" alt="Predicted MAST flux surfaces and betaN through one private shot"></td>
<td width="50%" align="center"><img src="docs/figures/diiid_bench.gif" width="90%" alt="EFIT, physics solve and Final 1 flux surfaces through one DIII-D bench shot"></td>
</tr>
<tr>
<td valign="top"><sub><b>MAST, zero-shot.</b> Final 1's normalised flux contours ψ<sub>N</sub> through one private MAST shot, with β<sub>N</sub> over time. No MAST label was used to produce or tune it: the shape comes from the coil currents, I<sub>p</sub> and Thomson profiles through the free-boundary solve, the closure and the twin correction.</sub></td>
<td valign="top"><sub><b>DIII-D bench.</b> One bench shot frame by frame. Black: EFIT reference. Blue: physics solve alone. Orange: Final 1 pipeline. The correction strengths are fitted here (cross-fitted by bench half) and the MAST variants were ranked here, so the selection is in-sample.</sub></td>
</tr>
</table>


**What is real and what is predicted.** Coil positions come from the challenge inputs and the DIII-D plasmas are EFIT reconstructions of real discharges. The MAST plasma is our prediction, drawn as submitted. It is smaller and less elongated than typical MAST plasmas and has no X-points, because the solve uses an up-down symmetric current density.

The [project page](https://nas01010101.github.io/neurips26-fusion-equilibrium-transfer/) plays the replays side by side with an interactive pipeline diagram. `make figures` rebuilds the figures; the transfer animation is rendered in Blender by `scripts/transfer_scene.py`.

## Results

| Final | MAST pipeline | Bench $S$ | Bench gain [95% CI] | $T_e$ check [95% CI] |
|---|---|---|---|---|
| 1 | closure, per-mode twin | 0.6272 | +0.0847 [+0.072, +0.098] | +0.0036 [+0.0015, +0.0059] |
| 2 | per-mode twin | 0.6211 | +0.0785 [+0.066, +0.092] | +0.0017 [+0.0002, +0.0031] |
| 3 | closure, blended twin | 0.6109 | +0.0684 [+0.059, +0.081] | +0.0010 [−0.0008, +0.0028] |

Bench gain is the change in $S$ over the solve alone (bench $S$ 0.5426); positive is better. For the $T_e$ check positive is worse. All three Finals carry the same DIII-D file.

The entry placed **joint third in Challenge 2** with **G = 0.864053**, from MAST S = 0.743107 and DIII-D S = 0.860025 ([official results](https://fusion-equilibrium-challenge.sophelio.io/results/)). The bench projected G = 0.950 for Final 1; the published score fell short of that, and the leaderboard reports only team scores. The technical report lists the possible causes.


## Reproduce

```
make vendor          # starter kit at the pinned commit (scorer, loaders, errata)
make setup           # uv environment from uv.lock (Python 3.12)
make test            # unit tests, no data needed
make weights         # sha256 check of weights/*.pkl
make reproduce-final N=1  # Final 1 (also 2, 3); compares printed hashes with docs/SUBMITTED.sha256
make reproduce-train # rebuild shipped weights
make results         # regenerate docs/results summaries from run summaries
make figures         # regenerate figures and animations from existing outputs

make data-train      # download the DIII-D train split
scripts/train.sh     # rebuild every file in weights/ and compare it with the shipped one
scripts/infer.sh 1   # rebuild Final 1 (also 2, 3) from the Final inputs and weights/
```

`scripts/infer.sh N` writes the two submission files of Final N under `$FUSION_RUNS_DIR/infer/final<N>/` and prints their sha256 next to `docs/SUBMITTED.sha256`. Data go to `./data` and outputs to `./runs`; set `DATA=` and `RUNS=` on the make line, or `FUSION_DATA_DIR` and `FUSION_RUNS_DIR` for the scripts. Every step is a `make` target in [docs/REPRODUCE.md](docs/REPRODUCE.md).

| Machine | `scripts/train.sh` | `scripts/infer.sh`, per Final | GPU-hours |
|---|---|---|---|
| Apple M4, 10 cores, 16 GB, 8 workers | 2 h 41 min | about 4 h 30 min | 0 |
| Intel i7-11800H, Linux, 12 workers | 4 h 43 min | 6 h 27 min | 0 |

Requirements: git, make and [uv](https://docs.astral.sh/uv/); about 90 GB for the DIII-D train split, 25 GB for its feature cache and 24 GB of outputs per `scripts/infer.sh` run, which streams the Final inputs from Hugging Face. On Linux set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`; the worker processes otherwise each start a full BLAS thread pool and the run is about 2.5× slower.

<details>
<summary><b>Release items asked by the organisers</b></summary>

| Item | Where |
|---|---|
| Pinned code | The Finals were built from commit `0e87dac` of the development repository. Here `weights/` and `uv.lock` are byte-identical to it; `src/` differs only in the default data and run directories |
| Weights | `weights/*.pkl`, sha256 in `docs/weights.sha256` (`make weights`) |
| Entrypoints | `scripts/train.sh` rebuilds every weight file; `scripts/infer.sh N` rebuilds Final N |
| Data provenance | Hugging Face `Sophelio/fusion-equilibrium-challenge` (DIII-D train split) and the pinned Final input revision, listed in docs/REPRODUCE.md. No MAST equilibrium data is used |
| Training budget | 2 h 41 min on a laptop CPU, 0 GPU-hours |
| Licence | MIT ([LICENSE](LICENSE)) |
| Methods report | [docs/METHODS.pdf](docs/METHODS.pdf) ([LaTeX source](docs/report/methods.tex)), with data-use disclosures |

</details>

<details>
<summary><b>Documents</b></summary>

| File | Content |
|---|---|
| [docs/paper.pdf](docs/paper.pdf) | Technical report, 12 pages |
| [docs/METHODS.pdf](docs/METHODS.pdf) | 3-page methods report sent to the organisers |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | Pins, commands and reproduction results on two machines |
| [docs/BENCH.md](docs/BENCH.md) | Plan and scores for choosing MAST pipeline changes on labelled DIII-D shots |
| [docs/SUBMISSIONS.md](docs/SUBMISSIONS.md) | Development-phase Codabench submissions with their public-test scores |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | Model inputs, outputs, evaluation and limitations |
| [docs/DATA_CARD.md](docs/DATA_CARD.md) | Dataset sources, splits and data-use boundary |

</details>

<details>
<summary><b>Code structure</b></summary>

```
src/fusion_eq/
  data.py, features.py, splits.py   DIII-D parquet to per-shot feature cache, shot-level folds
  models.py, evaluate.py            PCA + ridge model; training and scoring with the official scorer
  d3d_shrink.py                     q95/βN shrink of the DIII-D file
  greens.py, freeb.py, qprofile.py  coil Green's functions, free-boundary solve, q from a flux map
  mast.py, mast_batch.py            MAST predictor and the parallel per-shot runner
  mast_beta.py, mast_post.py        βN and time smoothing on a solved cache
  mast_smooth_cv.py                 label-free choice of the smoothing windows
  twin.py                           synthetic-twin residual model: gen, fit, modes, map, blend, apply
  closure.py                        current-profile exponent learned on DIII-D EFIT
  mast_vertical.py                  vertical shift from coil force balance
  d3d_bench.py                      MAST pipeline variants scored on labelled DIII-D shots
  te_check*.py, mast_bench.py       Thomson Te checks on MAST predictions (no labels)
  final_gate.py                     upload checks for a built Final
  make_submission.py, submit.py, swap_mast.py   npz writer and submission assembly
scripts/        train.sh and infer.sh entrypoints; plot_shot.py, figures.py, animations.py; npzcmp.py, global_scale.py
tests/          pytest suite
weights/        ridge, closure and twin pickles; hashes in docs/weights.sha256
docs/           paper.pdf, METHODS, REPRODUCE, BENCH, SUBMISSIONS, shot lists, gate config; project page (index.html, zoom.html, *.js), figures/
vendor/starter  challenge starter kit (cloned by make vendor, not tracked)
```

Plot one predicted shot from a solved cache, and rebuild the figures in `docs/figures`:
```
.venv/bin/python scripts/plot_shot.py $RUNS/infer/T1V/shot_0000.npz --frame 20 --out shot.png
.venv/bin/python scripts/figures.py
.venv/bin/python scripts/animations.py
```

</details>

**Security notes.** The weights are Python pickles: load them only from this repository or another source that you trust, since unpickling runs code. `uv.lock` pins the submitted environment. [Reproduction results](docs/REPRODUCE.md#reproduction-results) report where outputs match by hash and where they agree within numerical tolerances. `osv-scanner` flags known vulnerabilities in the pinned pillow, torch, filelock and setuptools; upgrade them for other uses.

## Citation

```
@misc{elghoudane2026fusionec,
  title  = {{TwinEq}: Label-Free Tokamak Equilibria Across Machines},
  author = {Elghoudane, Anas},
  note   = {Team nas\_2242, joint 3rd place, Challenge 2, NeurIPS 2026 Fusion Equilibrium Challenge},
  year   = {2026},
  doi    = {10.5281/zenodo.24640999},
  url    = {https://github.com/Nas01010101/neurips26-fusion-equilibrium-transfer}
}
```

## Licence

MIT ([LICENSE](LICENSE)). Claude Code (Claude Opus 5 and Opus 5.5) and Gemini 3.8 Flash helped write the code and monitor training runs; the author reviewed every run, score and submission.
