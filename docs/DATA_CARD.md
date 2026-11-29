# Data card

## Dataset and revision

The public DIII-D train split is from [Sophelio/fusion-equilibrium-challenge](https://huggingface.co/datasets/Sophelio/fusion-equilibrium-challenge). Final inputs are from `ganatma/fusion-equilibrium-challenge-final` at revision `965040c12b814f33c8e7209f6b1799932247e793`, as pinned in [REPRODUCE.md](REPRODUCE.md).

## Splits used

The ridge and all learned components use the public DIII-D train split. The DIII-D bench uses 300 train shots. Final MAST inputs are used for inference and synthetic equilibria; public-test MAST inputs are used only for label-free smoothing cross-validation.

## Data-use boundary

No MAST equilibrium data enters the pipeline from any source. MAST coil and Thomson geometry are read only from the organiser starter example's `coil_*` and `thomson_chord_*` columns, as documented in the `scripts/figures.py` docstring. No EFIT columns are read for that purpose.

## Licence and terms

See the [upstream dataset page](https://huggingface.co/datasets/Sophelio/fusion-equilibrium-challenge) for licence and terms. Final-input licence and terms: see upstream.
