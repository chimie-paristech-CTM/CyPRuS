import pandas as pd
import numpy as np
from argparse import ArgumentParser
from model_fp_selection.lib.fingerprints import get_df_rdkit_fingerprints, get_input_rdkit_fingerprints
from model_fp_selection.lib.fingerprints import get_df_morgan_fingerprints, get_input_morgan_fingerprints
from model_fp_selection.lib.fingerprints import get_df_rdkit_descriptors, get_input_rdkit_descriptors, get_input_descriptor_dict
from model_fp_selection.lib.fingerprints import get_df_chemeleon_fp, get_input_chemeleon_fp
from model_fp_selection.lib.RForest import RForest
from model_fp_selection.lib.acquire import upper_confidence_bound, get_seeds
from model_fp_selection.lib.utils_log import create_logger
import json
import logging
from pathlib import Path

import time
import warnings
# Ignore the specific FutureWarning
warnings.filterwarnings("ignore", message="'DataFrame.swapaxes' is deprecated and will be removed in a future version. Please use 'DataFrame.transpose' instead.")


parser = ArgumentParser()
parser.add_argument('--train-file', type=str, default='ruthenium_complexes_dataset.csv')
parser.add_argument('--pool-file', type=str, default='complexes.csv',
                    help='path to the input file')
parser.add_argument('--seed', type=int, default=10, help='initial seed')
parser.add_argument('--beta', type=float, default=1.2, help='beta value for UCB acquisition function')
parser.add_argument('--descriptors', default=False, action='store_true', help='use RDKit descriptors instead of fingerprints')
#parser.add_argument('--morgan', default=False, action='store_true', help='use Morgan FP instead of RDKit fingerprints')
parser.add_argument('--chemeleonfp', default=False, action='store_true', help='use CheMeleon FP instead of Morgan fingerprints')



if __name__ == "__main__":

    args = parser.parse_args()
    logger = create_logger(args.train_file.split('/')[-1].split('_')[0])
    df_train = pd.read_csv(args.train_file)
    df_pool = pd.read_csv(args.pool_file)


    """
    This script takes a generated library of compounds as an input and outputs pIC50 predictions for each compound.

    args:
        train-file : add this flag followed by the path to the original dataset used for training of the model
        pool-file : add this flag followed by the path to the generated library 
        seed : provide an optional seed for the random seed generator
        beta : provide a beta value for UCB acquisition functions
        descriptors : add this flag to use Descriptors instead of fingerprints for molecular representation
    
    returns:
        a CSV file with each prediction (pIC50 mean prediction and deviation) as well as one with compounds, their representation and their
        UCB, pIC50 and deviation scores.

    """

    hp_logger = logging.getLogger(__name__)

    # We store default parameters found during HP optimisation just in case the config files are missing

    DEFAULT_PARAMS = {
    "rf_descriptors":  {"max_depth": 29, "max_features": 0.4, "min_samples_leaf": 1, "n_estimators": 320},
    "rf_morgan": {"max_depth": 30, "max_features": 0.2, "min_samples_leaf": 1, "n_estimators": 200},
    "rf_rdkitfp": {"max_depth": 14, "max_features": 0.4, "min_samples_leaf": 2, "n_estimators": 350},
    "rf_chemeleonfp": {"max_depth": 25, "max_features": 0.4, "min_samples_leaf": 1, "n_estimators": 380},
}

    # This function loads hyperparameters from the JSON config files

    def load_params(path, model):
        path = Path(path)
        try:
            with open(path) as f:
                params = json.load(f)["params"]
            hp_logger.info(f"Loaded {model} parameters from {path}")
            print(f"Loaded {model} parameters from {path}")
            return params
        except FileNotFoundError:
            hp_logger.warning(f"{path} not found, using default {model} parameters")
            print(f"{path} not found, using default {model} parameters")
        except (json.JSONDecodeError, KeyError) as e:
            hp_logger.warning(f"{path} is invalid ({e!r}), using default {model} parameters")
            print(f"{path} is invalid ({e!r}), using default {model} parameters")
        return dict(DEFAULT_PARAMS[model])
    
    



    print('Predicting with CheMeleon FP')

    def timed(tag, t0=[time.time()]):
        now = time.time()
        print(f"{tag}: {now - t0[0]:.1f}s", flush=True)
        t0[0] = now

    df_train = get_df_chemeleon_fp(df_train)
    timed('df_train')
    df_pool = get_input_chemeleon_fp(df_pool)
    timed('df_pool')

    print(f'Length of training dataset after augmentation :{len(df_train)}')

    #Prepare the logger
    logger.info(f"beta: {args.beta}")
    for arg, value in sorted(vars(args).items()):
        logger.info("Argument %s: %r", arg, value)
        
    #Prepare the seeds
    seeds = get_seeds(args.seed, 1)
    logger.info(seeds)
    seed_max_value = [0, 0]

    for seed in seeds:

        params = load_params('./best_params_rf_chemeleonfp.json', "rf")

        model = RForest(**params, seed=seed, descriptors=True)
        
        # model = RForest(max_depth=int(25), n_estimators=int(380), 
        #     max_features=0.4, min_samples_leaf=int(1), seed=seed, descriptors=True)
        model.train(train=df_train, descriptors=True)
        timed('model.train')
        preds, vars, ID_list = model.get_means_and_vars(df_pool, descriptors=True)
        timed('get means and vars')
        # ucb = upper_confidence_bound(preds, vars, args.beta)
        # df_pool.reset_index(inplace=True)
        # df_pool[f'prediction {seed}'] = preds
        # df_pool[f'variance {seed}'] = vars
        # df_pool[f'ucb {seed}'] = ucb
        #df_pool.loc[:, f'prediction {seed}'] = preds
        #df_pool.loc[:, f'variance {seed}'] = vars
        #df_pool.loc[:, f'ucb {seed}'] = ucb
        # if ucb.max() > seed_max_value[1]:
        #     seed_max_value[0] = seed
        #     seed_max_value[1] = ucb.max()


    df_preds = pd.DataFrame()
    df_preds['pIC50'] = preds.reshape(-1)
    df_preds['Vars'] = vars.reshape(-1)
    df_preds['ID'] = np.array(ID_list)
    df_preds.to_csv(f'Prediction_chemeleon_fp.csv', sep=',', index=False)