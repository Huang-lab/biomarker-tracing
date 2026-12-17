"""Regression tests for `pleiotropy_score.py`, `univar_association_testing.py`, and `cross_disease_summary.py`."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python_main_cell_type_spec_method"))

from pipelines import cross_disease_summary  # noqa: E402
import pleiotropy_score  # noqa: E402
import univar_association_testing as uat  # noqa: E402
import utils  # noqa: E402


@pytest.fixture(scope="module")
def tutorial_atlas():
    return pd.read_csv(
        os.path.join(REPO, "tutorial", "human_protein_atlas_seismic_cell_spec_matrix.tsv"),
        sep="\t",
    ).set_index("gene")


def test_pleiotropy_propagates_missing_gene_id_lookup(tmp_path, monkeypatch, tutorial_atlas):
    (tmp_path / "DisA.csv").write_text(
        "Disease_category,Disease,Protein,Protein_definition,NB_individual,NB_case,HR[95%CI],P_value\n"
        "Chapter XI,DisA,GDF15,GDF15,1000,100,2.00 [1.50-2.60],1e-8\n"
    )
    monkeypatch.setattr(utils, "GENE_ID_SYMBOLS", str(tmp_path / "absent_sym.tsv"))
    monkeypatch.setattr(utils, "GENE_ID_HGNC", str(tmp_path / "absent_hgnc.tsv"))

    with pytest.raises(utils.MissingGeneIdLookup):
        pleiotropy_score.load_one_disease(str(tmp_path), "DisA", tutorial_atlas)

    out_dir = tmp_path / "pleio_out"
    args = SimpleNamespace(
        prot_data_path=str(tmp_path),
        atlas_smal_path=os.path.join(REPO, "tutorial", "human_protein_atlas_seismic_cell_spec_matrix.tsv"),
        save_path=str(out_dir),
        score="mean_z",
        exclude_same_category=1,
        hub_pval=1e-5,
    )
    with pytest.raises(utils.MissingGeneIdLookup):
        pleiotropy_score.main(args)


def test_pleiotropy_recovers_underflowed_and_subnormal_z_matching_signed_z_score(tmp_path, tutorial_atlas):
    (tmp_path / "HeartFailure.csv").write_text(
        "Disease_category,Disease,Protein,Protein_definition,NB_individual,NB_case,HR[95%CI],P_value\n"
        "Chapter IX,Heart failure,GDF15,GDF15,40000,1000,2.80 [2.68-2.93],0\n"
        "Chapter IX,Heart failure,WFDC2,WFDC2,40000,1000,1.60 [1.55-1.65],4.96e-311\n"
    )
    z_pleio, cat = pleiotropy_score.load_one_disease(str(tmp_path), "HeartFailure", tutorial_atlas)
    df_sum = utils.load_sumstats(str(tmp_path), "HeartFailure", tutorial_atlas).set_index("gene")
    z_expected = utils.signed_z_score(df_sum, "HR")

    assert cat == "Chapter IX"
    pd.testing.assert_series_equal(z_pleio, z_expected.rename("HeartFailure"))
    assert z_pleio.loc["ENSG00000130513"] > z_pleio.loc["ENSG00000101443"] > 37.5


def test_pleiotropy_filters_invalid_premapped_rows_and_handles_empty_disease(tmp_path, tutorial_atlas):
    g1, g2, g3 = tutorial_atlas.index[:3]
    (tmp_path / "PreDis.csv").write_text(
        "Disease_category,gene,HR,logHR,P_value\n"
        f"Chapter I,{g1},2.0,0.693147,1e-6\n"
        f"Chapter I,{g2},0.0,-inf,0.5\n"
        f"Chapter I,{g3},, , \n"
    )
    z, cat = pleiotropy_score.load_one_disease(str(tmp_path), "PreDis", tutorial_atlas)
    assert cat == "Chapter I"
    assert list(z.index) == [g1]
    assert np.isfinite(z.iloc[0])

    (tmp_path / "AllBlank.csv").write_text(
        "Disease_category,Disease,Protein,Protein_definition,NB_individual,NB_case,HR[95%CI],P_value\n"
        "Chapter I,AllBlank,GDF15,GDF15,1000,5,,\n"
    )
    with pytest.raises(ValueError, match="no usable"):
        pleiotropy_score.load_one_disease(str(tmp_path), "AllBlank", tutorial_atlas)


def test_pleiotropy_both_mode_writes_signed_and_abs_columns(tmp_path):
    genes = ["ENSG00001", "ENSG00002"]
    atlas_path = tmp_path / "atlas.tsv"
    pd.DataFrame({"gene": genes, "ct0": [0.8, 0.2], "ct1": [0.1, 0.9]}).to_csv(atlas_path, sep="\t", index=False)

    sum_dir = tmp_path / "sumstats"
    sum_dir.mkdir()
    # Bidirectional hub ENSG00001: strong risk in Chapter I (p=1e-10, HR=2.0), strong protective in Chapter II (p=1e-10, HR=0.5)
    # Target Chapter III sees signed mean_z == 0 across Chapters I+II, while mean_abs_z > 6
    for name, chap, hr1 in (("D1", "Chapter I", 2.0), ("D2", "Chapter II", 0.5), ("D3", "Chapter III", 2.0)):
        pd.DataFrame(
            {
                "Disease_category": [chap, chap],
                "gene": genes,
                "HR": [hr1, 1.01],
                "logHR": [np.log(hr1), np.log(1.01)],
                "P_value": [1e-10, 0.9],
            }
        ).to_csv(sum_dir / f"{name}.csv", index=False)

    out_dir = tmp_path / "pleio_both"
    args = SimpleNamespace(
        prot_data_path=str(sum_dir),
        atlas_smal_path=str(atlas_path),
        save_path=str(out_dir),
        score="both",
        exclude_same_category=1,
        hub_pval=1e-5,
    )
    pleiotropy_score.main(args)
    d3 = pd.read_csv(out_dir / "D3.tsv", sep="\t").set_index("gene")
    assert list(d3.columns) == ["pleiotropy", "pleiotropy_abs"]
    assert d3.loc["ENSG00001", "pleiotropy"] == pytest.approx(0.0, abs=1e-12)
    assert d3.loc["ENSG00001", "pleiotropy_abs"] == pytest.approx(stats.norm.isf(0.5e-10), rel=1e-6)


def test_univar_preserves_nan_gini_and_supports_minus_log10_pval_and_special_col_names(tmp_path):
    rng = np.random.default_rng(11)
    n = 40
    genes = [f"ENSG{i:05d}" for i in range(n)]
    mat = np.abs(rng.normal(size=(n, 3)))
    # First 5 genes have all-zero specificity -> Gini is undefined (NaN) and must NOT be imputed to 0.0
    mat[:5, :] = 0.0
    atlas = pd.DataFrame(mat, index=pd.Index(genes, name="gene"), columns=["organ_t-cells", "organ_ct.1", "organ_ct2"])
    atlas_path = tmp_path / "atlas.tsv"
    atlas.reset_index().to_csv(atlas_path, sep="\t", index=False)

    sum_dir = tmp_path / "sumstats"
    sum_dir.mkdir()
    pvals = rng.uniform(1e-6, 0.9, size=n)
    hrs = np.where(rng.normal(size=n) > 0, 1.5, 0.7)
    pd.DataFrame({"gene": genes, "HR": hrs, "logHR": np.log(hrs), "P_value": pvals}).to_csv(
        sum_dir / "ToyDis.csv", index=False
    )

    # External covar_df covers only the last (n - 3) genes and has a dotted column name
    cov_path = tmp_path / "covar.tsv"
    pd.DataFrame({"gene": genes[3:], "PC.1": rng.normal(size=n - 3)}).to_csv(cov_path, sep="\t", index=False)

    out_dir = tmp_path / "univar_out"
    args = SimpleNamespace(
        atlas_smal_path=str(atlas_path),
        prot_data_path=str(sum_dir),
        save_path=str(out_dir),
        disease="ToyDis",
        output_label="-log10(pval)",
        abs_hr=0,
        gene_weight_minmax=0,
        covar_df=str(cov_path),
        covar_gini=1,
        ztransform_type=-1,
        n_perm=50,
        perm_strata_col="PC.1",
        perm_n_strata=5,
        perm_seed=0,
    )
    uat.main(args)
    res = pd.read_csv(out_dir / "univar_regression_results.tsv", sep="\t")
    assert set(res["cell_tissue"]) == {"organ_t-cells", "organ_ct.1", "organ_ct2"}
    assert res["pval_predictor_one_side"].notna().all()
    # First 5 genes have NaN Gini (and first 3 lack PC.1), so exactly 35 complete-case genes remain -> df_resid = 35 - 4 = 31.
    # If .fillna(0.0) were present, all 40 genes would be kept (df_resid = 36).
    summary_txt = (out_dir / "model_summary.txt").read_text()
    assert "Df Residuals:                      31" in summary_txt


def test_cross_disease_summary_calibrates_finite_sample_mad_and_handles_constant_column(tmp_path):
    rng = np.random.default_rng(123)
    n_dis, n_ct = 20, 60

    # 1. Under 25 strict i.i.d. N(0, 1) null panels at min_diseases=20, false specificity_fdr <= 0.05 rate must stay low
    false_panels = 0
    for r in range(25):
        res_dir = tmp_path / f"null_{r}" / "univar"
        out_dir = tmp_path / f"null_{r}" / "summary"
        T = rng.normal(0.0, 1.0, size=(n_dis, n_ct))
        for d in range(n_dis):
            ddir = res_dir / f"Dis_{d:02d}"
            ddir.mkdir(parents=True)
            tvals = T[d]
            pvals = stats.norm.sf(tvals)
            pd.DataFrame(
                {
                    "cell_tissue": [f"ct_{c:02d}" for c in range(n_ct)],
                    "tval_predictor": tvals,
                    "fdr_one_side_predictor": pvals,
                }
            ).to_csv(ddir / "univar_regression_results.tsv", sep="\t", index=False)
        args = SimpleNamespace(
            results_dir=str(res_dir),
            save_path=str(out_dir),
            stat_col="tval_predictor",
            sig_col="fdr_one_side_predictor",
            thres=0.05,
            generic_frac=0.5,
            min_diseases=20,
        )
        cross_disease_summary.main(args)
        hits = pd.read_csv(out_dir / "disease_specific_hits.tsv", sep="\t")
        if (hits["specificity_fdr"] <= 0.05).any():
            false_panels += 1
    assert false_panels <= 3, f"specificity_fdr <= 0.05 fired in {false_panels}/25 strict null 20-disease panels"

    # 2. A planted strong disease-specific hit (+14 SD) is still detected, and a constant-t column does not poison FDR with NaNs
    res_dir = tmp_path / "planted" / "univar"
    out_dir = tmp_path / "planted" / "summary"
    T = rng.normal(0.0, 1.0, size=(n_dis, 10))
    T[:, 0] = 0.0  # constant t across all diseases -> mad == 0 and std == 0
    T[0, 1] = 14.0  # true disease-specific outlier
    for d in range(n_dis):
        ddir = res_dir / f"Dis_{d:02d}"
        ddir.mkdir(parents=True)
        pd.DataFrame(
            {
                "cell_tissue": [f"ct_{c:02d}" for c in range(10)],
                "tval_predictor": T[d],
                "fdr_one_side_predictor": stats.norm.sf(T[d]),
            }
        ).to_csv(ddir / "univar_regression_results.tsv", sep="\t", index=False)
    cross_disease_summary.main(
        SimpleNamespace(
            results_dir=str(res_dir),
            save_path=str(out_dir),
            stat_col="tval_predictor",
            sig_col="fdr_one_side_predictor",
            thres=0.05,
            generic_frac=0.5,
            min_diseases=20,
        )
    )
    hits = pd.read_csv(out_dir / "disease_specific_hits.tsv", sep="\t")
    assert hits["specificity_fdr"].notna().all()
    planted_row = hits[(hits["disease"] == "Dis_00") & (hits["cell_tissue"] == "ct_01")].iloc[0]
    assert planted_row["hit_class"] == "disease_specific"
