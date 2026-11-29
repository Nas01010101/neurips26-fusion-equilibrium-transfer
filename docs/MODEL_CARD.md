# Model card

## Finals

Final 1 runs the free-boundary solve, current-profile closure, per-mode twin correction and vertical shift. Final 2 runs the solve, per-mode twin correction and vertical shift. Final 3 runs the solve, current-profile closure, blended twin correction and vertical shift.

## Inputs and outputs

Inputs are coil currents, plasma current and Thomson scattering profiles supplied by the challenge. Each prediction contains a 65 × 65 poloidal-flux map, `q95` and `betaN` for every EFIT time.

## Training data

The DIII-D ridge, closure and twin correction strengths use public DIII-D train-split EFIT labels. Synthetic twins use solver-generated equilibria. No MAST equilibrium data enters the pipeline.

## Intended use

Research benchmark reproduction and analysis of the NeurIPS 2026 Fusion Equilibrium Challenge. It is not for plant control.

## Evaluation

The DIII-D bench is the labelled analogue of each MAST pipeline. It is in-sample with respect to the DIII-D training distribution and does not test MAST transfer, edge detection, `betaN`, time smoothing or flux offset. The committed table is in [results/bench_finals.csv](results/bench_finals.csv).

| Final | Pipeline | Bench S | Gain versus physics solve |
|---|---|---:|---:|
| 1 | closure, per-mode twin | 0.6272 | +0.0847 [+0.072, +0.098] |
| 2 | per-mode twin | 0.6211 | +0.0785 [+0.066, +0.092] |
| 3 | closure, blended twin | 0.6109 | +0.0684 [+0.059, +0.081] |

## Limitations

The bench gain did not transfer at the projected size to MAST. The model can fail when the solver fails, when a closure feature is missing, or when `q95` or `betaN` falls outside its accepted range. The fallback uses a Thomson-only shape and then fixed scalar values. The closure and twin-map transfer between different grids are heuristics. The $T_e$ check is a veto rather than a ranking because it ranked Development submissions in the opposite order to the server.

## Compute

Training took 2 h 41 min on an Apple M4 with 16 GB and eight workers, without a GPU. Inference took about 4 h 30 min per Final on that machine.
