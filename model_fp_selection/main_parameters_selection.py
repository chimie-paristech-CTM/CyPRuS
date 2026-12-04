import pandas as pd
from model_fp_selection.lib.utils_log import create_logger
from model_fp_selection.lib.fingerprints import get_df_morgan_fingerprints, get_df_rdkit_fingerprints, get_df_rdkit_descriptors, get_df_chemeleon_fp
from model_fp_selection.lib.final_functions import get_optimal_parameters_rf, get_cross_val_accuracy_rf, get_optimal_parameters_xgboost, get_cross_val_accuracy_xgboost, get_optimal_parameters_knn, get_cross_val_accuracy_knn
from model_fp_selection.lib.final_functions import get_optimal_parameters_gnn, get_cross_val_accuracy_gnn, get_optimal_parameters_gnn_gridsearch
from argparse import ArgumentParser
import random
import numpy as np
import torch
import json


import warnings
# Ignore the specific FutureWarning
warnings.filterwarnings("ignore", message="'DataFrame.swapaxes' is deprecated and will be removed in a future version. Please use 'DataFrame.transpose' instead.")


parser = ArgumentParser()
parser.add_argument('--input-file', type=str, default='../ruthenium_complexes_dataset.csv',
                    help='path to the input file')
parser.add_argument('--model', type=str, default='rf',
                    help='model architecture: rf, xgb, knn, gnn')
parser.add_argument('--repr', type=str, default='descriptors',
                    help='representation: descriptors, rdkitfp, morganfp, chemeleonfp, chemeleongnn')
parser.add_argument('--radius', type=int, default=2, choices=[0, 1, 2],
                    help='fingerprint radius: 0, 1, 2')
parser.add_argument('--nbits', type=int, default=1024, choices=[512, 1024, 2048],
                    help='fingerprint number of bits: 512, 1024, 2048')
parser.add_argument('--split_dir', type=str, default=None,
                    help='path to the folder containing the requested splits for the cross validation')
parser.add_argument('--n-fold', type=int, default=10,
                    help='the number of folds to use during cross validation')       


if __name__ == '__main__':
    # set up
    args = parser.parse_args()
    logger = create_logger(args.input_file.split('/')[-1].split('_')[0])
    n_fold = args.n_fold
    split_dir = args.split_dir


    """
    The following choice of Model + FP combination is made based on the results of running the main_model_fp_selection
    script. The best resulting combination may be entered here, to determine the best set of parameters to use.


    First, choose the Molecular Representation you want to use : morgan fingerprints, rdkit fingerprints or molecular descritpors.
    """


    def set_seed(seed=42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    set_seed(42)

    repr = args.repr
    model = args.model

    MAX_EVAL = 128      # Number of evaluations for hyperparameter search campaign

    df = pd.read_csv(args.input_file)

    #Morgan Fingerprint, various radius (2 and 3) and bits (512, 1024 and 2048)

    if repr == 'morganfp':

        r = args.radius
        nbits = args.nbits

        df = get_df_morgan_fingerprints(df, r, nbits, logger)

        desc_bool=False # boolean to add permutations of ligands in the training set, when the representations are concatenated
                        # together instead of summed together (RDKit descriptors and CheMeleon FP)

    #RDKit Fingerprint

    elif repr == 'rdkitfp':
        
        nbits = args.nbits
        
        df = get_df_rdkit_fingerprints(df, logger, nbits)
        
        desc_bool=False

    #RDKit Molecular Descriptors

    elif repr == 'descriptors':

        df = get_df_rdkit_descriptors(df, logger)

        desc_bool = True

    elif repr == 'chemeleonfp':
    #CheMeleon Fingerprints + GNN (both CheMeleon FPs and simple addition of SMILES are performed)

        df = pd.read_csv(args.input_file)
        df['ID']=[i for i in range(len(df))]
        df = get_df_chemeleon_fp(df, logger)

        desc_bool = True

    elif (repr == 'chemeleongnn' and model == 'gnn'):
    #CheMeleon Fingerprints + GNN (both CheMeleon FPs and simple addition of SMILES are performed)

        df = pd.read_csv(args.input_file)
        df['ID']=[i for i in range(len(df))]
        df = get_df_chemeleon_fp(df, logger)

        desc_bool = False

    
    # Let's make sure that integer parameters are saved as such and not as floats, and that floats are rounded to 2 decimals

    INT_PARAMS = {
        "rf":  ["max_depth", "min_samples_leaf", "n_estimators"],
        "xgb": ["max_depth", "n_estimators", "min_child_weight"],
        "knn": ["n_neighbors", "p"],
    }

    FLOAT_PARAMS = {          # parameter -> number of decimals
    "rf":  {"max_features": 2},
    "xgb": {"learning_rate": 2, "gamma": 2},
    "knn": {},
    }

    def clean_params(params, model):
        params = dict(params)
        for k in INT_PARAMS[model]:
            if k in params and params[k] is not None:
                params[k] = int(round(params[k]))
        for k, ndigits in FLOAT_PARAMS[model].items():
            if k in params and params[k] is not None:
                params[k] = round(float(params[k]), ndigits)
        return params


    # This functions saves parameters into JSON files that can be loaded in the prediction scripts

    def save_params(params, model, path, max_eval):
        with open(path, "w") as f:
            json.dump({"model": model, "max_eval": max_eval, "params": params}, f, indent=2,
            default=lambda o: o.item() if hasattr(o, "item") else str(o))

    """
    Then, choose the Model you want to use : RF, XGboost, KNN or GNN. 
    Be careful that descriptors is set to False or True, according to your previous choice !
    """

    # random forest 

    if model == 'rf':
        
        optimal_parameters_rf = get_optimal_parameters_rf(df, logger, max_eval=MAX_EVAL, descriptors=desc_bool)
        get_cross_val_accuracy_rf(df, logger, 10, optimal_parameters_rf, split_dir, descriptors=desc_bool)
        optimal_parameters = clean_params(optimal_parameters_rf, "rf")
        save_params(optimal_parameters, 'rf', f'best_params_{model}_{repr}.json', max_eval=MAX_EVAL)

    # xgboost

    elif model == 'xgb':

        optimal_parameters_xgboost = get_optimal_parameters_xgboost(df, logger, max_eval=MAX_EVAL, descriptors=desc_bool)
        get_cross_val_accuracy_xgboost(df, logger, 10, optimal_parameters_xgboost, split_dir, descriptors=desc_bool)
        optimal_parameters = clean_params(optimal_parameters_xgboost, "xgb")
        save_params(optimal_parameters, 'xgb', f'best_params_{model}_{repr}.json', max_eval=MAX_EVAL)

    # knn

    elif model == 'knn':
        optimal_parameters_knn = get_optimal_parameters_knn(df, logger, max_eval=MAX_EVAL, descriptors=desc_bool)
        get_cross_val_accuracy_knn(df, logger, 10, optimal_parameters_knn, split_dir, descriptors=desc_bool)
        optimal_parameters = clean_params(optimal_parameters_knn, "knn")
        save_params(optimal_parameters, 'knn', f'best_params_{model}_{repr}.json', max_eval=MAX_EVAL)

 
    # CheMeleon GNN

    elif model == 'gnn' and repr == 'chemeleongnn':

        optimal_parameters_gnn = get_optimal_parameters_gnn_gridsearch(df, logger, descriptors=desc_bool) 
        get_cross_val_accuracy_gnn(df, logger, 10, optimal_parameters_gnn, split_dir, descriptors=desc_bool)
        optimal_parameters = clean_params(optimal_parameters_gnn, "gnn")
        save_params(optimal_parameters, 'gnn', f'best_params_{model}_{repr}.json', max_eval="")


    
