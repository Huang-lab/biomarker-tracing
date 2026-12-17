"""
LASSO stability selection between cell-type specificity and protein disease statistics.

For one disease, repeatedly refits a LASSO of the protein disease-association
statistic on all cell-type specificity scores across many subsamples and over a
grid of regularization strengths (lambda). Each cell type gets a stability score =
the fraction of subsamples in which it is selected. Cell types whose stability
exceeds --thres are reported as robustly disease-associated.

Inputs : a genes x cell-tissues specificity matrix and one disease's summary statistics.
Outputs: feature_scores.tsv (per-lambda stability scores), regularization_path.pdf,
         selected_features_thres_<thres>.tsv, and cmd_args.json in --save_path.
"""
import pandas as pd
import numpy as np
import os, argparse, kneed, pickle, logging

import joblib
import sys
sys.modules['sklearn.externals.joblib'] = joblib
# stability-selection also imports sklearn.linear_model.base, which newer scikit-learn renamed to _base
import sklearn.linear_model._base as linear_model_base
sys.modules['sklearn.linear_model.base'] = linear_model_base

import warnings, json, logging
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.pipeline import Pipeline
from sklearn.utils import check_random_state
from stability_selection import StabilitySelection, plot_stability_path
from utils import *

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


warnings.simplefilter("ignore", RuntimeWarning)


def train(args, atlas_smal_merged: pd.DataFrame, prot_spec_final: pd.DataFrame):
    """
    Feature selection by stability selection
    """
    atlas_smal_merged, prot_spec_final = remove_na_from_training_data(atlas_smal_merged, prot_spec_final)

    # Initiate some variables
    obj = StandardScaler()
    col = "HR"
    if col not in prot_spec_final.columns: col = "OR"

    # Preprocess the data
    if (args.ztransform_type == 1): sub_atl = obj.fit_transform(atlas_smal_merged.to_numpy())
    elif (args.ztransform_type == 2): sub_atl = obj.fit_transform(atlas_smal_merged.to_numpy().T).T
    else: sub_atl = atlas_smal_merged.to_numpy()
    sub_atl = pd.DataFrame(sub_atl, columns=atlas_smal_merged.columns, index=atlas_smal_merged.index)
    tmp = sub_atl.merge(prot_spec_final[association_columns(prot_spec_final, col, "gene")].set_index("gene"), right_index=True, left_index=True)
    tmp, y, weight_col = prep_data(args, tmp, col)
    X = sub_atl.loc[tmp.index, :]

    if args.abs_hr == 1: y = y.abs()

    # Train the thing
    logging.info(X)
    logging.info(y)
    base_estimator = Pipeline([
        ('model', Lasso(max_iter=5000))
    ])

    lambda_array = np.logspace(-1, 0, 20)
    # Fixed seed so the subsamples, and so the stability scores, are the same on every run
    selector = StabilitySelection(base_estimator=base_estimator, lambda_name='model__alpha',
                              lambda_grid=lambda_array, random_state=0).fit(X, y)

    # Retrieve all stability scores
    scores = selector.stability_scores_ # shape = [n_features, n_alphas]

    # Every score is 0 when the whole penalty grid lies above alpha_max, the smallest penalty at which the LASSO on these
    # data keeps no coefficient: then nothing can be selected, whatever the data say, and the empty result looks like a finding.
    if not np.any(scores > 0):
        Xc = X.to_numpy(dtype=float) - X.to_numpy(dtype=float).mean(axis=0)
        alpha_max = np.max(np.abs(Xc.T @ (y.to_numpy(dtype=float) - y.to_numpy(dtype=float).mean()))) / len(y)
        raise ValueError(
            f"Stability selection kept no cell type at any of the {len(lambda_array)} penalties "
            f"({lambda_array.min():.3g} to {lambda_array.max():.3g}): on these data the LASSO already has no non-zero "
            f"coefficient above a penalty of about {alpha_max:.3g}. Rescale the inputs (--ztransform_type 1 z-scores each "
            f"cell type) or move the penalty grid; nothing was written."
        )
    os.makedirs(args.save_path, exist_ok=True)
    lambdas = [f"{i:.4f}" for i in lambda_array]
    logging.info(scores)
    score_df = pd.DataFrame(scores, columns=lambdas)
    score_df["feature_label"] = X.columns.tolist()
    score_df.to_csv(f"{args.save_path}/feature_scores.tsv", sep="\t", index=False)

    # Make a plot
    fig, ax = plot_stability_path(selector, threshold_highlight=args.thres)
    fig.savefig(f"{args.save_path}/regularization_path.pdf", bbox_inches="tight")

    # Print stuff
    inds_selected = selector.get_support(indices=True, threshold=args.thres)
    selected_features = X.columns[inds_selected].tolist()
    res = pd.DataFrame({"selected_features": selected_features})
    res.to_csv(f"{args.save_path}/selected_features_thres_{args.thres}.tsv", sep="\t", index=False)


def main(args):
    args_dict = dict(vars(args))
    args.abs_hr = args.abs_hr == 1

    # Load in the atlas data
    atlas_smal = pd.read_csv(args.atlas_smal_path, sep="\t").set_index("gene")

    # Load in prot data
    logging.info("Loading prot data...")
    # Dispatches on the file's own columns: a `gene` column means pre-mapped
    # Ensembl IDs and is read directly; otherwise it is UK Biobank Phenome-Proteome
    # and goes through load_prot_data. A failure in either is raised, not swallowed.
    prot_spec_final = load_sumstats(args.prot_data_path, args.disease, atlas_smal)

    # Train before writing provenance files so an aborted run leaves no misleading cmd_args.json behind
    train(args, atlas_smal, prot_spec_final)

    os.makedirs(args.save_path, exist_ok=True)
    with open(f"{args.save_path}/cmd_args.json", "w") as json_file:
        json.dump(args_dict, json_file, indent=4)
    prot_spec_final.to_csv(f"{args.save_path}/prot_spec_final.tsv", sep="\t", index=False)
    

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--atlas_smal_path", type=str, help="Atlas smal path")
    parser.add_argument("--prot_data_path", type=str, help="Prot path")
    parser.add_argument("--save_path", type=str)
    parser.add_argument("--disease", type=str)
    parser.add_argument("--output_label", type=str, default="HR")

    parser.add_argument("--abs_hr", type=int, default=0, help="Whether to set HR to abs value")
    parser.add_argument("--gene_weight_minmax", type=int, default=0, help="Whether to minmax gene weight")
    parser.add_argument("--thres", type=float, default=0.8, help="Cutoff to choose values")

    parser.add_argument("--ztransform_type", type=int, default=1, help="Whether to z transform on each cell type (1) or each gene (2)")

    args = parser.parse_args()
    main(args)