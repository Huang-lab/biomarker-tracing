"""Regression tests for `pipeline_yml/univar_multivar_sample.yml`, `pipelines/pipeline_univar_to_multivar.py`,
and `stability_analyses.py` failure handling.

Covers:
1. Both shipped pipeline YAMLs (`tutorial/` and `pipeline_yml/`) configure `stability_selection.ztransform_type: 1`.
2. `pipeline_univar_to_multivar.py` exits non-zero when any enabled step (`pleiotropy`, `univariate`,
   `elasticnet_kfold`, `stability_selection`, `random_forest`, `cross_disease`) fails.
3. A failed univariate rerun never feeds a stale `univar_regression_results.tsv` from an earlier run into
   downstream multivariate steps.
4. `pipeline_univar_to_multivar.py` launches child scripts via `sys.executable` rather than bare `"python"`,
   working when `python` is absent from `PATH`.
5. When `stability_analyses.py` aborts above `alpha_max`, it does not write or overwrite `cmd_args.json`
   or `prot_spec_final.tsv`.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import scipy.stats as stats
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_synthetic_inputs(tmp_path, spread=0.05, n=120, p=4, seed=7):
    rng = np.random.default_rng(seed)
    genes = [f"ENSG{i:05d}" for i in range(n)]
    atlas = pd.DataFrame(
        np.abs(rng.normal(scale=spread, size=(n, p))),
        index=pd.Index(genes, name="gene"),
        columns=[f"organ_ct{j}" for j in range(p)],
    )
    atlas_path = tmp_path / "atlas.tsv"
    atlas.reset_index().to_csv(atlas_path, sep="\t", index=False)

    x0 = (atlas["organ_ct0"] - atlas["organ_ct0"].mean()) / atlas["organ_ct0"].std()
    z = rng.normal(scale=1.5, size=n) + 4.0 * x0.to_numpy()
    prot_dir = tmp_path / "sumstats" / "panel"
    prot_dir.mkdir(parents=True)
    prot = pd.DataFrame(
        {
            "gene": genes,
            "HR": np.where(z > 0, 1.4, 0.7),
            "logHR": np.where(z > 0, np.log(1.4), np.log(0.7)),
            "P_value": 2 * stats.norm.sf(np.abs(z)),
        }
    )
    prot.to_csv(prot_dir / "SynDis.csv", index=False)
    return atlas_path, tmp_path / "sumstats", "panel"


def _base_config(atlas_path, prot_root, folder, save_path, stab_z=1):
    return {
        "execution": {"mode": "local"},
        "constants": {
            "univar_script_path": "python_main_cell_type_spec_method/univar_association_testing_auto-script.py",
            "enet_script_path": "python_main_cell_type_spec_method/elastic_kfold_ver2_auto-script.py",
            "rf_script_path": "python_main_cell_type_spec_method/tree_based_methods_auto-script.py",
            "stab_sele_script_path": "python_main_cell_type_spec_method/stability_analyses_auto-script.py",
        },
        "inputs": {
            "atlas_smal_path": str(atlas_path),
            "save_path": str(save_path),
            "save_path_suffix": "",
            "disease_prot_dir": str(prot_root),
            "disease_folder_name": folder,
            "disease_name": ["all"],
        },
        "univariate": {
            "run": 1,
            "covar_df": "None",
            "covar_gini": 0,
            "abs_hr": 0,
            "output_label": "z_score",
            "ztransform_type": -1,
            "n_perm": 0,
            "perm_seed": 0,
            "perm_n_strata": 1,
            "perm_strata_col": "None",
            "pleiotropy": {"run": 0, "save_dir": None, "score": "mean_z", "exclude_same_category": 1},
        },
        "univar_to_multivar": {"column_to_choose": "fdr_one_side_predictor", "thres": 0.05},
        "cross_disease": {"run": 0, "sig_col": "fdr_one_side_predictor", "thres": 0.05, "generic_frac": 0.5, "min_diseases": 20},
        "elasticnet_kfold": {
            "run": 0,
            "num_alpha": 5,
            "num_folds": 3,
            "gene_weight": 0,
            "abs_hr": 0,
            "output_label": "z_score",
            "ztransform_type": -1,
            "pos_coef": 0,
        },
        "random_forest": {
            "run": 0,
            "param_search": 0,
            "num_trees": 10,
            "min_samples_split": 10,
            "min_samples_leaf": 2,
            "max_samples": 0.7,
            "kfold_n": 3,
            "n_permute_repeat": 2,
            "abs_hr": 0,
            "output_label": "z_score",
            "ztransform_type": -1,
        },
        "stability_selection": {
            "run": 1,
            "thres": 0.6,
            "abs_hr": 0,
            "output_label": "z_score",
            "ztransform_type": stab_z,
        },
    }


def _run_driver(tmp_path, cfg, env=None):
    yml = tmp_path / "cfg.yml"
    yml.write_text(yaml.safe_dump(cfg))
    run_env = dict(os.environ) if env is None else env
    if env is None:
        run_env["PATH"] = f"{os.path.dirname(sys.executable)}:{run_env.get('PATH', '')}"
    return subprocess.run(
        [sys.executable, "pipelines/pipeline_univar_to_multivar.py", "--yml_file", str(yml)],
        cwd=REPO,
        env=run_env,
        capture_output=True,
        text=True,
    )


def test_shipped_pipeline_yml_uses_valid_stability_ztransform():
    for rel in ("tutorial/univar_multivar_sample.yml", "pipeline_yml/univar_multivar_sample.yml"):
        with open(os.path.join(REPO, rel)) as f:
            cfg = yaml.safe_load(f)
        assert cfg["stability_selection"]["ztransform_type"] == 1, f"{rel} still ships non-selecting ztransform_type"


def test_driver_exits_nonzero_and_preserves_provenance_when_stability_fails(tmp_path):
    atlas_path, prot_root, folder = _make_synthetic_inputs(tmp_path, spread=0.02)
    out_dir = tmp_path / "out_existing"
    stab_dir = out_dir / folder / "stability_analyses" / "SynDis"
    stab_dir.mkdir(parents=True)
    (stab_dir / "cmd_args.json").write_text(json.dumps({"ztransform_type": 1}))
    (stab_dir / "selected_features_thres_0.6.tsv").write_text("selected_features\norgan_ct0\n")

    cfg = _base_config(atlas_path, prot_root, folder, out_dir, stab_z=-1)
    res = _run_driver(tmp_path, cfg)
    assert res.returncode != 0
    assert json.loads((stab_dir / "cmd_args.json").read_text())["ztransform_type"] == 1

    out_fresh = tmp_path / "out_fresh"
    cfg_fresh = _base_config(atlas_path, prot_root, folder, out_fresh, stab_z=-1)
    res_fresh = _run_driver(tmp_path, cfg_fresh)
    assert res_fresh.returncode != 0
    fresh_stab = out_fresh / folder / "stability_analyses" / "SynDis"
    assert not (fresh_stab / "cmd_args.json").exists()
    assert not (fresh_stab / "prot_spec_final.tsv").exists()


def test_driver_does_not_reuse_stale_univariate_results_when_univariate_fails(tmp_path):
    atlas_path, prot_root, folder = _make_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "out_stale"
    univar_dir = out_dir / folder / "univar_association_testing" / "SynDis"
    univar_dir.mkdir(parents=True)
    pd.DataFrame(
        {"cell_tissue": ["organ_ct0", "organ_ct1"], "fdr_one_side_predictor": [1e-6, 1e-4]}
    ).to_csv(univar_dir / "univar_regression_results.tsv", sep="\t", index=False)

    cfg = _base_config(atlas_path, prot_root, folder, out_dir, stab_z=1)
    cfg["univariate"]["covar_df"] = str(tmp_path / "nonexistent_covar.tsv")
    res = _run_driver(tmp_path, cfg)
    assert res.returncode != 0
    stab_dir = out_dir / folder / "stability_analyses" / "SynDis"
    assert not (stab_dir / "selected_features_thres_0.6.tsv").exists()


def test_driver_uses_sys_executable_without_python_on_path(tmp_path):
    atlas_path, prot_root, folder = _make_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "out_sys_exec"
    cfg = _base_config(atlas_path, prot_root, folder, out_dir, stab_z=1)
    cfg["stability_selection"]["run"] = 0

    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    env = {**os.environ, "PATH": str(empty_bin)}
    res = _run_driver(tmp_path, cfg, env=env)
    assert res.returncode == 0, f"driver failed without python on PATH:\n{res.stderr}"
    assert (out_dir / folder / "univar_association_testing" / "SynDis" / "univar_regression_results.tsv").exists()


def test_driver_exits_nonzero_when_cross_disease_summary_fails(tmp_path):
    atlas_path, prot_root, folder = _make_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "out_cd_fail"
    cfg = _base_config(atlas_path, prot_root, folder, out_dir, stab_z=1)
    cfg["univariate"]["run"] = 0
    cfg["stability_selection"]["run"] = 0
    cfg["cross_disease"]["run"] = 1
    # No univariate results exist, so cross_disease_summary.py hits KeyError/empty frame and exits 1
    res = _run_driver(tmp_path, cfg)
    assert res.returncode != 0


def test_driver_exits_nonzero_when_pleiotropy_elasticnet_or_rf_fails(tmp_path):
    atlas_path, prot_root, folder = _make_synthetic_inputs(tmp_path)
    # 1. Pleiotropy fails on empty sumstats folder
    empty_root = tmp_path / "empty_sumstats"
    (empty_root / folder).mkdir(parents=True)
    cfg_p = _base_config(atlas_path, empty_root, folder, tmp_path / "out_p", stab_z=1)
    cfg_p["univariate"]["pleiotropy"]["run"] = 1
    cfg_p["univariate"]["run"] = 0
    cfg_p["stability_selection"]["run"] = 0
    assert _run_driver(tmp_path, cfg_p).returncode != 0

    # 2. ElasticNet fails on invalid output_label
    cfg_e = _base_config(atlas_path, prot_root, folder, tmp_path / "out_e", stab_z=1)
    cfg_e["stability_selection"]["run"] = 0
    cfg_e["elasticnet_kfold"]["run"] = 1
    cfg_e["elasticnet_kfold"]["output_label"] = "nonexistent_col"
    assert _run_driver(tmp_path, cfg_e).returncode != 0

    # 3. Random forest fails on invalid output_label
    cfg_r = _base_config(atlas_path, prot_root, folder, tmp_path / "out_r", stab_z=1)
    cfg_r["stability_selection"]["run"] = 0
    cfg_r["random_forest"]["run"] = 1
    cfg_r["random_forest"]["output_label"] = "nonexistent_col"
    assert _run_driver(tmp_path, cfg_r).returncode != 0

