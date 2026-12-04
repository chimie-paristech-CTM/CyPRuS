import pandas as pd
from model_fp_selection.lib.nested_final_functions import get_nested_cross_val_accuracy_rf, get_nested_cross_val_accuracy_xgboost, get_nested_cross_val_accuracy_knn, get_nested_cross_val_accuracy_mlp
from model_fp_selection.lib.fingerprints import get_df_morgan_fingerprints, get_df_rdkit_fingerprints, get_df_rdkit_descriptors, get_df_chemeleon_fp
from model_fp_selection.lib.utils_log import create_logger
from argparse import ArgumentParser

import warnings
# Ignore the specific FutureWarning
warnings.filterwarnings("ignore", message="'DataFrame.swapaxes' is deprecated and will be removed in a future version. Please use 'DataFrame.transpose' instead.")


parser = ArgumentParser()
parser.add_argument('--input-file', type=str, default='../ruthenium_complexes_dataset.csv',
                    help='path to the input file')
parser.add_argument('--model', type=str, default='rf',
                    help='model architecture: rf, xgb or knn')
parser.add_argument('--repr', type=str, default='descriptors',
                    help='representation: descriptors, rdkitfp, morganfp, chemeleonfp')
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
    model = args.model
    repr = args.repr

    df = pd.read_csv(args.input_file)

    """
    We are going through all the possible combinations of fingerprints/descriptors and models. For each combination,
    the results RMSE and MAE are outputed in the logger. 

    """

    # Morgan Fingerprints

    if repr == 'morganfp':


        r = args.radius
        nbits = args.nbits

        df = get_df_morgan_fingerprints(df, r, nbits,logger)

        if model == 'rf':

            # random forest

            get_nested_cross_val_accuracy_rf(df, logger, 4, split_dir)

        elif model == 'xgb':

            # xgboost

            get_nested_cross_val_accuracy_xgboost(df, logger, 4, split_dir)

        elif model == 'knn':

            # knn

            get_nested_cross_val_accuracy_knn(df, logger, 4, split_dir)

        else: 
            print('Incorrect model argument. Terminating script.')


    # RDKit Fingerprints

    elif repr == 'rdkitfp':

        nbits = args.nbits

        df = pd.read_csv(args.input_file)

        df = get_df_rdkit_fingerprints(df, logger, nbits)

        if model == 'rf':

            # random forest 

            get_nested_cross_val_accuracy_rf(df, logger, 4, split_dir)

        elif model == 'xgb':
            # xgboost
            
            get_nested_cross_val_accuracy_xgboost(df, logger, 4, split_dir)

        elif model == 'knn':

            # knn
            
            get_nested_cross_val_accuracy_knn(df, logger, 4, split_dir)

        else: 
            print('Incorrect model argument. Terminating script.')


    # RDKit Molecular Descriptors

    elif repr == 'descriptors':

        df = pd.read_csv(args.input_file)
        df = get_df_rdkit_descriptors(df, logger)

        if model == 'rf':
            
            #rf
        
            get_nested_cross_val_accuracy_rf(df, logger, 4, split_dir, descriptors=True)
            
        elif model == 'xgb':

            #xgboost
        
            get_nested_cross_val_accuracy_xgboost(df, logger, 4, split_dir, descriptors=True)
            
        elif model == 'knn':    
        
            #knn
        
            get_nested_cross_val_accuracy_knn(df, logger, 4, split_dir, descriptors=True) 
        
        else: 
            print('Incorrect model argument. Terminating script.')

    # CheMeleon Fingerprint

    elif repr == 'chemeleonfp':

        df = pd.read_csv(args.input_file)
        df = get_df_chemeleon_fp(df)

        if model == 'rf':

            #rf
            
            get_nested_cross_val_accuracy_rf(df, logger, 4, split_dir, descriptors=True)
            
        elif model == 'xgb':
            
            #xgboost
            
            get_nested_cross_val_accuracy_xgboost(df, logger, 4, split_dir, descriptors=True)

        elif model == 'knn':

            #knn
            
            get_nested_cross_val_accuracy_knn(df, logger, 4, split_dir, descriptors=True) 
        
        else: 
            print('Incorrect model argument. Terminating script.')

    else: 
        print('Incorrect representation argument. Terminating script.')


