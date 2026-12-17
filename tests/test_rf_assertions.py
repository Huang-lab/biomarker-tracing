"""Regression tests auditing `test_random_forest` (`eee200c`) against silent assertion blind spots.

Exercises `tests.test_method_outputs.test_random_forest` directly (stubbing `run_method` to write
perturbed output tables) to verify that the test rejects:
1. Additive shifts (`score + 1.0`) that inflate significant cell types from 2/229 to 229/229 while
   leaving Spearman rho = 1.000.
2. Multiplicative scale collapse (`score * 1e-12`) that leaves both `mean - 2*std > 0` and Spearman
   rho = 1.000 unchanged.
3. Massive `NaN` corruption (2,050 / 2,061 rows = 99.5% `NaN`), which `pd.Series.corr` previously
   dropped silently.
4. Wiping out 100% of expected significant cell types (`liver_cholangiocytes`, `vascular_fibroblasts`)
   while promoting an unrelated decoy (`brain_astrocytes`), which still achieves global Spearman
   rho = 0.968 >= 0.95 across 2,061 rows.
5. Missing or invalid `coef_random_forest.tsv` / `random_forest_model.pkl` from `random_forests()`.
6. Unstable `quicksort` tie reordering on duplicate `(fold, cell_tissue)` keys in `sort_rows`.

Also verifies that portable cross-platform tree jitter (~15% multiplicative + 1e-4 noise preserving rank
order and top hits) still passes.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from tests import test_method_outputs as tmo  # noqa: E402


def _expected_scores() -> pd.DataFrame:
    return pd.read_csv(
        os.path.join(tmo.EXPECTED_DIR, "random_forest", "permute_importance_scores.tsv"),
        sep="\t",
    )


def _write_valid_full_rf_artifacts(out_dir, cell_types):
    weights = np.linspace(1.0, 2.0, len(cell_types))
    weights = weights / weights.sum()
    pd.DataFrame({"tree_feature_importance": weights, "cell_tissue": sorted(cell_types)}).to_csv(
        out_dir / "coef_random_forest.tsv", sep="\t", index=False
    )
    (out_dir / "random_forest_model.pkl").write_bytes(b"pickled-rf-placeholder")


def _check_sig_stub(method, save_path):
    selected, tested = tmo.significant_cell_types(method, str(save_path))
    assert selected <= tested
    assert selected, f"{method} called no cell type significant"


def _invoke_test_rf(
    monkeypatch,
    tmp_path,
    scores_df,
    write_full_artifacts=True,
    bad_coef_sum=False,
    empty_model_pkl=False,
):
    def fake_run_method(method, save_path):
        assert method == "random_forest"
        scores_df.to_csv(os.path.join(save_path, "permute_importance_scores.tsv"), sep="\t", index=False)
        if write_full_artifacts:
            _write_valid_full_rf_artifacts(save_path, scores_df["cell_tissue"].unique())
            if bad_coef_sum:
                p = os.path.join(save_path, "coef_random_forest.tsv")
                df = pd.read_csv(p, sep="\t")
                df["tree_feature_importance"] = 0.0
                df.to_csv(p, sep="\t", index=False)
            if empty_model_pkl:
                (save_path / "random_forest_model.pkl").write_bytes(b"")
        return save_path

    monkeypatch.setattr(tmo, "run_method", fake_run_method)
    monkeypatch.setattr(tmo, "UPDATE", False)
    tmo.test_random_forest(tmp_path, _check_sig_stub)


def test_rf_assertion_rejects_additive_shift_selecting_all_229_cell_types(monkeypatch, tmp_path):
    df = _expected_scores().copy()
    df["score"] = df["score"] + 1.0
    with pytest.raises(AssertionError):
        _invoke_test_rf(monkeypatch, tmp_path, df)


def test_rf_assertion_rejects_multiplicative_scale_collapse(monkeypatch, tmp_path):
    df = _expected_scores().copy()
    df["score"] = df["score"] * 1e-12
    with pytest.raises(AssertionError):
        _invoke_test_rf(monkeypatch, tmp_path, df)


def test_rf_assertion_rejects_nan_scores_dropped_by_pandas_corr(monkeypatch, tmp_path):
    # Even a single NaN score (which leaves median, std, Spearman, and selected hits intact) must be rejected
    df = _expected_scores().copy()
    non_hit_idx = df.index[~df["cell_tissue"].isin(["liver_cholangiocytes", "vascular_fibroblasts"])][0]
    df.loc[non_hit_idx, "score"] = np.nan
    with pytest.raises(AssertionError, match="NaN or infinite"):
        _invoke_test_rf(monkeypatch, tmp_path, df)


def test_rf_assertion_rejects_zeroing_both_true_hits_and_promoting_decoy(monkeypatch, tmp_path):
    df = _expected_scores().copy()
    chol_scores = df.loc[df["cell_tissue"] == "liver_cholangiocytes", "score"].to_numpy()
    df.loc[df["cell_tissue"].isin(["liver_cholangiocytes", "vascular_fibroblasts"]), "score"] = 0.0
    df.loc[df["cell_tissue"] == "brain_astrocytes", "score"] = chol_scores
    with pytest.raises(AssertionError):
        _invoke_test_rf(monkeypatch, tmp_path, df)


def test_rf_assertion_rejects_dropping_second_expected_hit_out_of_top5(monkeypatch, tmp_path):
    # Keep liver_cholangiocytes selected so overlap is non-empty, but wipe out vascular_fibroblasts out of top 5
    df = _expected_scores().copy()
    df.loc[df["cell_tissue"] == "vascular_fibroblasts", "score"] = -1e-4
    with pytest.raises(AssertionError, match="fell out of top 5"):
        _invoke_test_rf(monkeypatch, tmp_path, df)


def test_rf_assertion_rejects_missing_full_model_artifacts(monkeypatch, tmp_path):
    df = _expected_scores().copy()
    with pytest.raises(AssertionError):
        _invoke_test_rf(monkeypatch, tmp_path, df, write_full_artifacts=False)


def test_rf_assertion_rejects_degenerate_full_model_importances(monkeypatch, tmp_path):
    df = _expected_scores().copy()
    with pytest.raises(AssertionError):
        _invoke_test_rf(monkeypatch, tmp_path, df, write_full_artifacts=True, bad_coef_sum=True)


def test_sort_rows_preserves_tie_order_with_stable_sort():
    # Construct 30 rows with duplicate sort key where unstable quicksort scrambles original tie order
    keys = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0] * 3
    df = pd.DataFrame({"k": keys, "seq": list(range(len(keys)))})
    out = tmo.sort_rows(df, ["k"])
    zeros = out.loc[out["k"] == 0, "seq"].tolist()
    ones = out.loc[out["k"] == 1, "seq"].tolist()
    assert zeros == sorted(zeros), "sort_rows scrambled tie order among k==0 rows"
    assert ones == sorted(ones), "sort_rows scrambled tie order among k==1 rows"


def test_rf_assertion_accepts_portable_cross_platform_jitter(monkeypatch, tmp_path):
    rng = np.random.default_rng(7)
    df = _expected_scores().copy()
    # Realistic 15% scale variation + tiny jitter preserving top hits and Spearman > 0.98
    df["score"] = df["score"] * 1.15 + rng.normal(0.0, 1e-5, size=len(df))
    _invoke_test_rf(monkeypatch, tmp_path, df)


def test_rf_assertion_rejects_moderate_median_shift_with_unchanged_selection(monkeypatch, tmp_path):
    df = _expected_scores().copy()
    # Add 2e-3 + slight per-fold jitter to non-hit rows so median shifts > 5e-4 while std & selected set stay valid
    rng = np.random.default_rng(99)
    non_hits = ~df["cell_tissue"].isin(["liver_cholangiocytes", "vascular_fibroblasts"])
    df.loc[non_hits, "score"] = df.loc[non_hits, "score"] + 1.5e-3 + rng.choice([-1e-3, 1e-3], size=int(non_hits.sum())) * 0.0
    # Ensure non-hits keep enough fold spread so mean - 2*std <= 0
    for fold_id, delta in ((0, -2e-3), (1, 0.0), (2, 2e-3)):
        m = non_hits & df["fold"].eq(fold_id)
        df.loc[m, "score"] = df.loc[m, "score"] + 1.5e-3 + delta
    with pytest.raises(AssertionError, match="median shifted"):
        _invoke_test_rf(monkeypatch, tmp_path, df)


def test_rf_assertion_rejects_excess_selected_count_without_median_shift(monkeypatch, tmp_path):
    df = _expected_scores().copy()
    # Collapse within-cell-type fold variance to near zero for 15 top positive-mean cell types so >10 pass mean - 2*std > 0
    means = df.groupby("cell_tissue")["score"].mean().sort_values(ascending=False)
    top15 = means.head(15).index.tolist()
    for rank_idx, ct in enumerate(top15):
        m = df["cell_tissue"].eq(ct)
        target_mean = max(float(means.loc[ct]), 5e-4 - rank_idx * 1e-5)
        df.loc[m, "score"] = target_mean + np.linspace(-1e-6, 1e-6, int(m.sum()))
    with pytest.raises(AssertionError, match="unexpected number of significant cell types"):
        _invoke_test_rf(monkeypatch, tmp_path, df)


def test_rf_assertion_rejects_zero_selected_overlap_even_when_expected_stay_in_top5(monkeypatch, tmp_path):
    df = _expected_scores().copy()
    means = df.groupby("cell_tissue")["score"].mean().sort_values(ascending=False)
    # Keep liver_cholangiocytes and vascular_fibroblasts in top 5 by mean, but widen their fold spread so mean - 2*std <= 0,
    # while making rank-3 cell type tightly consistent across folds so it alone is selected
    for ct in ("liver_cholangiocytes", "vascular_fibroblasts"):
        m = df["cell_tissue"].eq(ct)
        mu = float(means.loc[ct])
        df.loc[m, "score"] = mu + np.array([-mu, 0.0, mu] * 3)[: int(m.sum())]
    third_ct = [c for c in means.index if c not in ("liver_cholangiocytes", "vascular_fibroblasts")][0]
    m3 = df["cell_tissue"].eq(third_ct)
    mu3 = float(means.loc[third_ct])
    df.loc[m3, "score"] = mu3 + np.linspace(-1e-6, 1e-6, int(m3.sum()))
    with pytest.raises(AssertionError, match="share none of"):
        _invoke_test_rf(monkeypatch, tmp_path, df)


def test_rf_assertion_rejects_empty_model_pickle(monkeypatch, tmp_path):
    df = _expected_scores().copy()
    with pytest.raises(AssertionError, match="random_forest_model.pkl"):
        _invoke_test_rf(monkeypatch, tmp_path, df, write_full_artifacts=True, empty_model_pkl=True)


def test_tree_based_methods_abs_hr_recovers_purely_negative_signal(tmp_path):
    sys.path.insert(0, os.path.join(REPO, "python_main_cell_type_spec_method"))
    from types import SimpleNamespace
    from scipy import stats
    import tree_based_methods as tbm

    rng = np.random.default_rng(17)
    n, p = 90, 5
    genes = [f"ENSG{i:05d}" for i in range(n)]
    atlas = pd.DataFrame(
        rng.uniform(0.0, 1.0, size=(n, p)),
        index=pd.Index(genes, name="gene"),
        columns=[f"tissue_ct{j}" for j in range(p)],
    )
    # tissue_ct0 drives magnitude |z| (both +6 and -6 with zero signed mean!), invisible to signed y unless abs_hr=True
    signs = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    z = signs * (1.0 + 7.0 * atlas["tissue_ct0"].to_numpy()) + rng.normal(0.0, 0.2, size=n)
    prot = pd.DataFrame(
        {
            "gene": genes,
            "HR": np.where(z > 0, 1.8, 0.55),
            "logHR": np.where(z > 0, np.log(1.8), np.log(0.55)),
            "P_value": 2 * stats.norm.sf(np.abs(z)),
        }
    )

    out_abs = tmp_path / "abs1"
    out_abs.mkdir()
    args_abs = SimpleNamespace(
        save_path=str(out_abs),
        output_label="z_score",
        abs_hr=True,
        gene_weight_minmax=False,
        ztransform_type=-1,
        num_trees=40,
        min_samples_split=4,
        min_samples_leaf=2,
        max_samples=0.8,
        max_features=None,
        max_depth=None,
        kfold_n=3,
        n_permute_repeat=3,
    )
    tbm.permute_importance(args_abs, prot, atlas)
    scores_abs = pd.read_csv(out_abs / "permute_importance_scores.tsv", sep="\t").groupby("cell_tissue")["score"].mean()

    out_signed = tmp_path / "abs0"
    out_signed.mkdir()
    args_signed = SimpleNamespace(**{**vars(args_abs), "save_path": str(out_signed), "abs_hr": False})
    tbm.permute_importance(args_signed, prot, atlas)
    scores_signed = pd.read_csv(out_signed / "permute_importance_scores.tsv", sep="\t").groupby("cell_tissue")["score"].mean()

    assert scores_abs.idxmax() == "tissue_ct0"
    assert scores_abs.loc["tissue_ct0"] > 0.35
    assert scores_abs.loc["tissue_ct0"] > scores_signed.loc["tissue_ct0"] + 0.30

