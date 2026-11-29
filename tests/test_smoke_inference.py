"""Offline inference smoke test for the shipped ridge, MAST solver, and twin weights."""
import pickle
import sys
import time
import types
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def synthetic_row(frames: int = 3) -> dict:
    """One MAST-format input row with a horizontal Thomson profile and coil signals in kA."""
    times = np.arange(frames, dtype=float) * 5.0
    return {
        "efit_grid_R": np.linspace(0.18, 1.8, 65),
        "efit_grid_Z": np.linspace(-1.1, 1.1, 65),
        "efit_times": times,
        "magnetics_time": times,
        "magnetics_plasma_current": np.full(frames, 600.0),
        "magnetics_tf_current": np.full(frames, 100.0),
        "magnetics_sol_current": np.full(frames, 15.0),
        "magnetics_p2_current": np.full(frames, 8.0),
        "coil_R": np.array([0.15, 0.15, 1.75, 1.75]),
        "coil_Z": np.array([-1.0, 1.0, -1.0, 1.0]),
        "coil_input_column": np.array(
            ["magnetics_sol_current", "magnetics_sol_current", "magnetics_p2_current", "magnetics_p2_current"]
        ),
        "thomson_core_times": times,
        "synthetic_thomson_R": np.linspace(0.35, 1.35, 11),
        "synthetic_thomson_Te": np.full((frames, 11), 800.0),
        "synthetic_thomson_ne": np.array([[0.0, 0.1, 0.5, 0.9, 1.0, 1.0, 0.9, 0.5, 0.1, 0.0, 0.0]] * frames),
    }


def install_data_fixes_stub(monkeypatch):
    module = types.ModuleType("data_fixes")

    def align_mast_thomson_core(row):
        return row["synthetic_thomson_R"], row["synthetic_thomson_Te"], row["synthetic_thomson_ne"]

    module.align_mast_thomson_core = align_mast_thomson_core
    monkeypatch.setitem(sys.modules, "data_fixes", module)

    lcfs = types.ModuleType("lcfs")

    def extract_lcfs(psi, R, Z, machine, mask_coarse, mask_f, n_iter=14, n_points=256):
        theta = np.linspace(0, 2 * np.pi, n_points)
        return np.column_stack([0.85 + 0.45 * np.cos(theta), 0.65 * np.sin(theta)])

    lcfs.extract_lcfs = extract_lcfs
    monkeypatch.setitem(sys.modules, "lcfs", lcfs)

    derive = types.ModuleType("derive")

    def bilinear(values, R, Z, rq, zq):
        return np.array([values[np.abs(Z - z).argmin(), np.abs(R - r).argmin()] for r, z in zip(rq, zq)])

    derive._bilinear = bilinear
    derive.magnetic_axis = lambda psi, R, Z, machine, mask: (0.85, 0.0, len(Z) // 2, len(R) // 2)
    derive._points_in_polygon = lambda R, Z, points: ((R - 0.85) / 0.45) ** 2 + (Z / 0.65) ** 2 <= 1
    monkeypatch.setitem(sys.modules, "derive", derive)


def test_shipped_weights_run_offline_on_synthetic_inputs(monkeypatch):
    install_data_fixes_stub(monkeypatch)
    import fusion_eq.make_submission as submission
    from fusion_eq.mast import predict_mast
    from fusion_eq.twin import mast_apply
    import fusion_eq.qprofile as qprofile

    row = synthetic_row()
    start = time.perf_counter()
    ridge = pickle.loads((ROOT / "weights/ridge32-ipx-clip-v200.pkl").read_bytes())
    features = np.broadcast_to((ridge._lo + ridge._hi) / 2, (len(row["efit_times"]), len(ridge._lo))).copy()
    monkeypatch.setattr(submission, "row_features", lambda _: features)
    d3d = submission.predict_diiid(row, ridge)

    mast = predict_mast(row, freeb_iter=1, q_from_psi=False)
    twin = pickle.loads((ROOT / "weights/twin-mast-mode.pkl").read_bytes())
    monkeypatch.setattr(qprofile, "q_at", lambda *args, **kwargs: np.nan)
    corrected = mast_apply(row, {**mast, "method": "freeb"}, twin, c=1.0)
    elapsed = time.perf_counter() - start

    for psi, q95, beta_n in ((d3d["psirz"], d3d["q95"], d3d["betaN"]),
                             (corrected["psirz"], corrected["q95"], corrected["betaN"])):
        assert psi.shape == (3, 65, 65)
        assert q95.shape == beta_n.shape == (3,)
        assert np.isfinite(psi).all()
        assert np.isfinite(q95).all()
        assert np.isfinite(beta_n).all()
    assert elapsed < 120, f"smoke inference took {elapsed:.1f}s"
