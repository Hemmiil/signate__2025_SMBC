# 提出用ファイルの作成
import x03_simple_models

def main():
    model_id = "0102"
    params = {
        "learning_rate": 0.01,
        "num_leaves": 100,
        "max_depth": -1,
        "min_data_in_leaf": 10,
        "feature_fraction": 0.6,
        "bagging_fraction": 0.6,
        "bagging_freq": 0,
        "lambda_l1": 100,
        "lambda_l2": 0,
        "n_estimators": 100,
        "random_state": 42,
        "val_length": 8760
      }
    savedir = "0604_08:46"

    x03_simple_models.crt_submission(
        model_id=model_id, params=params, savedir=savedir
    )
if __name__ == "__main__":
    main()