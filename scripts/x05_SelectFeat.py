import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from sklearn.linear_model import  Lasso
from sklearn.metrics import mean_squared_error
import numpy as np
from sklearn.preprocessing import RobustScaler, StandardScaler
import pandas as pd
import optuna
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
import time
import os
import json


timestamp = time.strftime("%m%d%H%M")
DIR_PATH = f"data/05_xgboost/{timestamp}"
NUM_COL_IMP = 50
IMP_THRESHOLD = 0.001
VAL_SIZE = 8760
LEARN_START = 0

memo = """
特徴量、2015, 2016, 2017年で相関係数が安定して大きかったものを厳選
"""

if not os.path.exists(DIR_PATH):
    os.makedirs(DIR_PATH)
with open(f"{DIR_PATH}/memo.txt", "w") as f:
    f.write(memo)

class F():
    def __init__(self):
        self.X, self.y1, self.time = self.f01__get_data()

        self.scaler_x, self.scaler_y = None, None

        self.test_size = 8760
        self.X_scaled_cv, self.y1_scaled_cv = None, None
        self.X_test = None

        self.m_train, self.m_val = [], []
        self.lgbm_m_train, self.lgbm_m_val = [], []
        self.features = []

        self.optuna_results_catboost = None
        self.y_pred_test_rescaled = None

    def f01__get_data(self):
        df = pd.read_csv("data/train_feat6.csv") #.iloc[:-8760]
        X = df.drop(["price_actual", 'time', 'f07__datetime'], axis="columns")
        y1 = df[["price_actual"]]
        time = pd.to_datetime(df["time"])
        return X, y1, time

    def f02__scalers(self):
        self.scaler_x = RobustScaler()
        self.scaler_y = RobustScaler()

        X_scaled = pd.DataFrame(
            self.scaler_x.fit_transform(self.X), columns=self.X.columns
        )
        self.y1_scaled_cv = self.scaler_y.fit_transform(self.y1.iloc[:-self.test_size])
        self.X_scaled_cv = X_scaled.iloc[:-self.test_size]

        self.X_scaled_test = X_scaled.iloc[-self.test_size:]

        self.time_cv = self.time.iloc[:-self.test_size]
        self.time_test = self.time.iloc[-self.test_size:]

    def f02__scalers_st(self):
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()

        X_scaled = pd.DataFrame(
            self.scaler_x.fit_transform(self.X), columns=self.X.columns
        )
        self.y1_scaled_cv = self.scaler_y.fit_transform(self.y1.iloc[:-self.test_size])
        self.X_scaled_cv = X_scaled.iloc[:-self.test_size]

        self.X_scaled_test = X_scaled.iloc[-self.test_size:]

        self.time_cv = self.time.iloc[:-self.test_size]
        self.time_test = self.time.iloc[-self.test_size:]


    def f03__cross_validation_lasso(self):
        for alpha in [1e-3, 1e-2, 1e-1, 1, 10, 100]:
            m_train_, m_val_ = [], []
            features_ = []

            for val_size in [8760, int(8760*1.2), int(8760*0.8)]:
                X_scaled_train = self.X_scaled_cv.iloc[:-val_size]
                X_scaled_val = self.X_scaled_cv.iloc[-val_size:]
                y1_scaled_train = self.y1_scaled_cv[:-val_size]
                y1_scaled_val = self.y1_scaled_cv[-val_size:]

                model = Lasso(alpha=alpha, max_iter=10000, )
                model.fit(X_scaled_train, y1_scaled_train)
                y_pred_train = model.predict(X_scaled_train)
                y_pred_val = model.predict(X_scaled_val)

                y_pred_train_rescaled = self.scaler_y.inverse_transform(pd.DataFrame(y_pred_train))
                y_pred_val_rescaled = self.scaler_y.inverse_transform(pd.DataFrame(y_pred_val))

                m_train_.append(
                    np.sqrt(
                        mean_squared_error(
                            self.y1.iloc[:-(self.test_size + val_size)],
                            y_pred_train_rescaled
                        )
                    )
                )

                m_val_.append(
                    np.sqrt(
                        mean_squared_error(
                            self.y1.iloc[-(self.test_size + val_size):-self.test_size],
                            y_pred_val_rescaled
                        )
                    )
                )

                features_.append(
                    {k: v for k, v in zip(
                        list(model.feature_names_in_[model.coef_ != 0]),
                        list(model.coef_[model.coef_ != 0]),
                    )}
                )
            self.m_train.append(m_train_)
            self.m_val.append(m_val_)
            self.features.append(features_)

    def f04__optuna_catboost(self, n_trials=30):
        val_sizes = [int(VAL_SIZE * r) for r in [1.0, 1.2, 0.8]]

        trial_results = []

        def objective(trial):
            params = {
                "objective": f"Quantile:alpha={trial.suggest_float('Quantile:alpha',0.4,1.0)}",
                'grow_policy':'Depthwise',
                'leaf_estimation_method':'Exact',
                'learning_rate':trial.suggest_float('learning_rate',0.001,0.2),
                'n_estimators':trial.suggest_int('n_estimators',100,1000),
                'depth':trial.suggest_int('depth',6,10),
                'l2_leaf_reg':trial.suggest_float('l2_leaf_reg',1.0,5.0),
                'random_strength':trial.suggest_float('random_strength',0.1,1.0),
                'bagging_temperature':trial.suggest_float('bagging_temperature',0.1,1.0),
                'min_data_in_leaf':trial.suggest_int('min_data_in_leaf',10,200),
                'leaf_estimation_iterations':5,
                # 'num_leaves':trial.suggest_int('num_leaves',30,60),
                'logging_level':'Silent',
            }
            early_stop = trial.suggest_int("early_stopping_rounds", 60, 150)
            weight_type = trial.suggest_categorical("weight_type", ["none", "linear", "exponential"])


            train_rmses = []
            val_rmses = []
            feats_importance = []

            for val_size in val_sizes:
                X_train = self.X_scaled_cv.iloc[:-val_size]
                X_val = self.X_scaled_cv.iloc[-val_size:]
                y_train = self.y1_scaled_cv[:-val_size]
                y_val = self.y1_scaled_cv[-val_size:]

                # 重みの生成
                if weight_type == "none":
                    sample_weight = None
                elif weight_type == "linear":
                    sample_weight = np.linspace(1.0, 2.0, len(X_train))
                elif weight_type == "exponential":
                    sample_weight = np.exp(np.linspace(0, 1, len(X_train)))

                model = CatBoostRegressor(**params)
                model.fit(
                    X_train,
                    y_train,
                    eval_set=(X_val, y_val),
                    sample_weight=sample_weight,
                    early_stopping_rounds=early_stop,
                )

                y_pred_train = model.predict(X_train)
                y_pred_val = model.predict(X_val)
                y_pred_train_rescaled = self.scaler_y.inverse_transform(pd.DataFrame(y_pred_train))
                y_pred_val_rescaled = self.scaler_y.inverse_transform(pd.DataFrame(y_pred_val))
                y_train_rescaled = self.y1.iloc[:-(self.test_size + val_size)]
                y_val_rescaled = self.y1.iloc[-(self.test_size + val_size):-self.test_size]

                rmse_train = np.sqrt(mean_squared_error(y_train_rescaled, y_pred_train_rescaled))
                rmse_val = np.sqrt(mean_squared_error(y_val_rescaled, y_pred_val_rescaled))
                train_rmses.append(rmse_train)
                val_rmses.append(rmse_val)
                feats_importance.append(
                    {k: v for k, v in zip(
                        X_train.columns,
                        model.get_feature_importance()
                    )}
                )

            trial_results.append({
                "params": params,
                "val_rmse_1.0": val_rmses[0],
                "val_rmse_1.2": val_rmses[1],
                "train_rmse": train_rmses,
                "early_stopping": early_stop,
                "feats_importance": feats_importance,
                "weight_type": weight_type,
            })
            dirpath = DIR_PATH
            if not os.path.exists(dirpath):
                os.makedirs(dirpath)
            with open(f"{dirpath}/catboost_optuna.json", "w") as f:
                json.dump(trial_results, f, indent=2)

            return val_rmses[0]

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)

        self.best_params_catboost = study.best_params
        self.optuna_results_catboost = trial_results

        # --- 最終学習用パラメータ整備 ---
        final_params = self.best_params_catboost.copy()
        weight_type = final_params.pop("weight_type")
        early_stopping = final_params.pop("early_stopping_rounds", 50)

        # objective（文字列型）は明示的に渡す
        objective_str = f"Quantile:alpha={final_params.pop('Quantile:alpha')}"

        final_model_params = {
            **final_params,
            "objective": objective_str,
            "verbose": 0,
            "random_seed": 42,
        }

        # --- 重みの定義 ---
        if weight_type == "none":
            sample_weight = None
        elif weight_type == "linear":
            sample_weight = np.linspace(1.0, 2.0, len(self.X_scaled_cv))
        elif weight_type == "exponential":
            sample_weight = np.exp(np.linspace(0, 1, len(self.X_scaled_cv)))
        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")

        # --- 最終モデル学習 ---
        self.best_model_catboost = CatBoostRegressor(**final_model_params)
        self.best_model_catboost.fit(
            self.X_scaled_cv,
            self.y1_scaled_cv,
            sample_weight=sample_weight,
            early_stopping_rounds=early_stopping,
        )

        # --- テスト予測と逆正規化 ---
        self.catboost_cv_pred_scaled = self.best_model_catboost.predict(self.X_scaled_cv)
        self.catboost_cv_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.catboost_cv_pred_scaled))
        ).reshape(-1)

        self.catboost_test_pred_scaled = self.best_model_catboost.predict(self.X_scaled_test)
        self.catboost_test_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.catboost_pred_scaled))
        ).reshape(-1)

    def f05_1_select_features(self):
        import json
        with open(
            "data/05_LassoCV5/lgbm_optuna.json", "r"
        ) as f:
            lgbm_optuna = json.load(f)

        df_importance = pd.DataFrame()

        for i in range(len(lgbm_optuna)):
            df_importance[i] = lgbm_optuna[i]["feats_importance"][0]

        df_importance_mean = df_importance.mean(axis="columns")
        return df_importance_mean[df_importance_mean > 0].index.tolist()

    def f05_2_select_features(self):
        # cv と test で分布が異なる特徴量を削除。詳細はnote/n12.ipynb
        # XGBoost で重要度が小さい特徴量を除外
        import json
        with open(
            "/Users/henmi_note/signate/data/05_xgboost_ens_CV/06281619/xgboost_optuna.json", "r"
        ) as f:
            lgbm_optuna = json.load(f)

        with open(
            "notes/n12/col_imp.json", "r"
        ) as f:
            col_imp = json.load(f)

        df_importance = pd.DataFrame()

        for i in range(len(lgbm_optuna)):
            df_importance[i] = lgbm_optuna[i]["feats_importance"][0]

        df_importance_mean = df_importance.mean(axis="columns")
        ret_feats = df_importance_mean[df_importance_mean > IMP_THRESHOLD].index.tolist()

        for col in list(col_imp.keys())[:NUM_COL_IMP]:
            if col in ret_feats:
                ret_feats.remove(col)
        return ret_feats

    def f05_3_select_features(self):
        # cv と test で分布が異なる特徴量を削除。詳細はnote/n12.ipynb
        import json
        with open(
            "notes/n12/col_imp.json", "r"
        ) as f:
            col_imp = json.load(f)

        ret_feats = self.X.columns.tolist()

        for col in list(col_imp.keys())[:NUM_COL_IMP]:
            if col in ret_feats:
                ret_feats.remove(col)
        return ret_feats

    def f05_4_select_features(self):
        # cv と test で分布が異なる特徴量を削除。詳細はnote/n12.ipynb
        # 記号由来の特徴量を削除
        import json
        with open(
            "notes/n12/col_imp.json", "r"
        ) as f:
            col_imp = json.load(f)

        ret_feats = self.X.columns.tolist()

        for col in list(col_imp.keys())[:NUM_COL_IMP]:
            if col in ret_feats:
                ret_feats.remove(col)

        category_flags = [
            "weather_id", "weather_main", "weather_description", "weather_icon"
        ]

        category_cols = [col for col in ret_feats if (category_flags[0] in col) or (category_flags[1] in col) or (category_flags[2] in col) or (category_flags[3] in col)]
        for col in category_cols:
            if col in set(ret_feats):
                ret_feats.remove(col)

        return ret_feats

    def f05_5_select_features(self):
        # path = "data/00_configs/feat__diff_lag_ma.json"
        path = "data/00_configs/feats_drop_fossil_diff_3.json"
        with open(path, "r") as f:
            feats = json.load(f)

        path = "data/00_configs/drop_feats_with_ma.json"
        with open(path, "r") as f:
            drop_feats = set(json.load(f)[:-(50 - NUM_COL_IMP)])
        feats = [feat for feat in feats if feat not in drop_feats]
        return feats
    def f05_6_select_features(self):
        # path = "data/00_configs/feat__diff_lag_ma.json"
        path = "data/00_configs/feat__highcorr.json"
        with open(path, "r") as f:
            feats = json.load(f)

        return feats


    def f05__optuna_catboost_RFE(self, n_trials=30):
        val_sizes = [int(VAL_SIZE * r) for r in [1.0, 1.2]]

        trial_results = []

        selected_features = self.f05_5_select_features()

        def objective(trial):
            params = {
                "objective": f"Quantile:alpha={trial.suggest_float('Quantile:alpha',0.6,0.8)}",
                'grow_policy':'Depthwise',
                'leaf_estimation_method':'Exact',
                'learning_rate':trial.suggest_float('learning_rate',0.001,0.2),
                'n_estimators':trial.suggest_int('n_estimators',300, 500),
                'depth':trial.suggest_int('depth',6,14),
                'l2_leaf_reg':trial.suggest_float('l2_leaf_reg',1.0,5.0),
                'random_strength':trial.suggest_float('random_strength',0.1,1.0),
                'bagging_temperature':trial.suggest_float('bagging_temperature',0.1,1.0),
                'min_data_in_leaf':trial.suggest_int('min_data_in_leaf',10,100),
                'leaf_estimation_iterations':5,
                # 'num_leaves':trial.suggest_int('num_leaves',30,60),
                'logging_level':'Silent',
            }
            early_stop = trial.suggest_int("early_stopping_rounds", 2, 200)
            weight_type = trial.suggest_categorical("weight_type", ["none", "linear", "exponential", "manual"])
            # weight_type = trial.suggest_categorical("weight_type", ["manual"])


            train_rmses = []
            val_rmses = []
            feats_importance = []

            for val_size in val_sizes:
                X_train = self.X_scaled_cv.iloc[:-val_size][selected_features]
                X_val = self.X_scaled_cv.iloc[-val_size:][selected_features]
                y_train = self.y1_scaled_cv[:-val_size]
                y_val = self.y1_scaled_cv[-val_size:]
                time_train = self.time_cv.iloc[:-val_size]
                time_test = self.time_cv.iloc[-val_size:]

                # 重みの生成
                if weight_type == "none":
                    sample_weight = None
                elif weight_type == "linear":
                    sample_weight = np.linspace(1.0, 2.0, len(X_train))
                elif weight_type == "exponential":
                    sample_weight = np.exp(np.linspace(0, 1, len(X_train)))
                elif weight_type == "manual":
                    date_weight_labels = {
                        2015: 2,
                        2016: 1,
                        2017: 1.5,
                        2018: 1
                    }
                    sample_weight = pd.to_datetime(time_train).apply(lambda x: date_weight_labels[
                        (x.year)
                    ])

                model = CatBoostRegressor(**params)
                model.fit(
                    X_train,
                    y_train,
                    eval_set=(X_val, y_val),
                    sample_weight=sample_weight,
                    early_stopping_rounds=early_stop,
                )

                y_pred_train = model.predict(X_train)
                y_pred_val = model.predict(X_val)
                y_pred_train_rescaled = self.scaler_y.inverse_transform(pd.DataFrame(y_pred_train))
                y_pred_val_rescaled = self.scaler_y.inverse_transform(pd.DataFrame(y_pred_val))
                y_train_rescaled = self.y1.iloc[:-(self.test_size + val_size)]
                y_val_rescaled = self.y1.iloc[-(self.test_size + val_size):-self.test_size]

                rmse_train = np.sqrt(mean_squared_error(y_train_rescaled, y_pred_train_rescaled))
                rmse_val = np.sqrt(mean_squared_error(y_val_rescaled, y_pred_val_rescaled))
                train_rmses.append(rmse_train)
                val_rmses.append(rmse_val)
                feats_importance.append(
                    {k: v for k, v in zip(
                        X_train.columns,
                        model.get_feature_importance()
                    )}
                )

            trial_results.append({
                "params": params,
                "val_rmse_1.0": val_rmses[0],
                "val_rmse_1.2": val_rmses[1],
                "train_rmse": train_rmses,
                "early_stopping": early_stop,
                "feats_importance": feats_importance,
                "weight_type": weight_type,
            })
            dirpath = DIR_PATH
            if not os.path.exists(dirpath):
                os.makedirs(dirpath)
            with open(f"{dirpath}/catboost_optuna.json", "w") as f:
                json.dump(trial_results, f, indent=2)

            return val_rmses[1]

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)

        self.best_params_catboost = study.best_params
        self.optuna_results_catboost = trial_results

        # --- 最終学習用パラメータ整備 ---
        print("flag: 1")
        final_params = self.best_params_catboost.copy()
        weight_type = final_params.pop("weight_type")
        early_stopping = final_params.pop("early_stopping_rounds", 50)

        # objective（文字列型）は明示的に渡す
        objective_str = f"Quantile:alpha={final_params.pop('Quantile:alpha')}"

        final_model_params = {
            **final_params,
            "objective": objective_str,
            "verbose": 0,
            "random_seed": 42,
        }

        # --- 重みの定義 ---
        if weight_type == "none":
            sample_weight = None
        elif weight_type == "linear":
            sample_weight = np.linspace(1.0, 2.0, len(self.X_scaled_cv))
        elif weight_type == "exponential":
            sample_weight = np.exp(np.linspace(0, 1, len(self.X_scaled_cv)))
        elif weight_type == "manual":
            date_weight_labels = {
                2015: 2,
                2016: 1,
                2017: 1.5,
                2018: 1
            }
            sample_weight = pd.to_datetime(self.time_cv).apply(lambda x: date_weight_labels[
                (x.year)
            ])

        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")

        # --- 最終モデル学習 ---
        self.best_model_catboost = CatBoostRegressor(**final_model_params)
        print("flag: 2")
        self.best_model_catboost.fit(
            self.X_scaled_cv[selected_features],
            self.y1_scaled_cv,
            sample_weight=sample_weight,
            early_stopping_rounds=early_stopping,
        )

        # --- テスト予測と逆正規化 ---
        print("flag: 3")
        self.catboost_cv_pred_scaled = self.best_model_catboost.predict(self.X_scaled_cv[selected_features])
        print("flag: 4")
        self.catboost_cv_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.catboost_cv_pred_scaled))
        ).reshape(-1)

        print("flag: 5")
        self.catboost_test_pred_scaled = self.best_model_catboost.predict(self.X_scaled_test[selected_features])
        print("flag: 6")
        self.catboost_test_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.catboost_test_pred_scaled))
        ).reshape(-1)

    def f05__catboost_final(self):
        selected_features = self.f05_2_select_features()
        self.optuna_results_catboost = {}
        # --- 最終学習用パラメータ整備 ---
        print("flag: 1")
        final_params = {
            "Quantile:alpha": 0.6185723111812336,
            "grow_policy": "Depthwise",
            "leaf_estimation_method": "Exact",
            "learning_rate": 0.0684467819050985,
            "n_estimators": 336,
            "depth": 13,
            "l2_leaf_reg": 2.5795765432897473,
            "random_strength": 0.8633292778836006,
            "bagging_temperature": 0.9945053470337448,
            "min_data_in_leaf": 99,
            "leaf_estimation_iterations": 5,
            "logging_level": "Silent"
            }
        weight_type = "linear"
        early_stopping = 95

        # objective（文字列型）は明示的に渡す
        objective_str = f"Quantile:alpha={final_params.pop('Quantile:alpha')}"

        final_model_params = {
            **final_params,
            "objective": objective_str,
            # "verbose": 0,
            "random_seed": 42,
        }

        # --- 重みの定義 ---
        if weight_type == "none":
            sample_weight = None
        elif weight_type == "linear":
            sample_weight = np.linspace(1.0, 2.0, len(self.X_scaled_cv.iloc[VAL_SIZE:]))
        elif weight_type == "exponential":
            sample_weight = np.exp(np.linspace(0, 1, len(self.X_scaled_cv.iloc[VAL_SIZE:])))
        elif weight_type == "manual":
            date_weight_labels = {
                2015: 2,
                2016: 1,
                2017: 1.5,
                2018: 1
            }
            sample_weight = pd.to_datetime(self.time_cv.iloc[VAL_SIZE:]).apply(lambda x: date_weight_labels[
                (x.year)
            ])

        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")

        # --- 最終モデル学習 ---
        self.best_model_catboost = CatBoostRegressor(**final_model_params)
        print("flag: 2")
        self.best_model_catboost.fit(
            self.X_scaled_cv[selected_features].iloc[VAL_SIZE:],
            self.y1_scaled_cv[VAL_SIZE:],
            sample_weight=sample_weight,
            early_stopping_rounds=early_stopping,
        )

        # --- テスト予測と逆正規化 ---
        print("flag: 3")
        self.catboost_cv_pred_scaled = self.best_model_catboost.predict(self.X_scaled_cv[selected_features])
        print("flag: 4")
        self.catboost_cv_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.catboost_cv_pred_scaled))
        ).reshape(-1)

        print("flag: 5")
        self.catboost_test_pred_scaled = self.best_model_catboost.predict(self.X_scaled_test[selected_features])
        print("flag: 6")
        self.catboost_test_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.catboost_test_pred_scaled))
        ).reshape(-1)

    def f05__optuna_xgboost_RFE(self, n_trials=30):
        val_sizes = [int(8760 * r) for r in [1.2]]
        trial_results = []
        selected_features = self.f05_6_select_features()
        print(len(selected_features))

        def objective(trial):
            params = {
                "objective": "reg:quantileerror",
                'eval_metric':'rmse',
                #'learning_rate':trial.suggest_float('learning_rate',0.1,0.5, log=True),
                'learning_rate':trial.suggest_float('learning_rate',0.001,0.1, log=True),
                'n_estimators':trial.suggest_int('n_estimators',100,1000),
                'max_depth':trial.suggest_int('max_depth',1,15),
                'min_child_weight':trial.suggest_int('min_child_weight',1,15),
                'gamma':trial.suggest_float('gamma',1e-2,1,log=True),
                'subsample':trial.suggest_float('subsample',0.5,1.0),
                'colsample_bytree':trial.suggest_float('colsample_bytree',0.1, 1.0),
                'lambda':trial.suggest_float('lambda',0.001,1.0, log=True),
                'quantile_alpha':trial.suggest_float('quantile_alpha',0.1,0.9),
                'verbosity': 0,
            }
            weight_type = trial.suggest_categorical("weight_type", ["none", "linear", "exponential",])
            train_rmses = []
            val_rmses = []
            feats_importance = []

            for val_size in val_sizes:
                X_train = self.X_scaled_cv.iloc[:-val_size][selected_features]
                X_val = self.X_scaled_cv.iloc[-val_size:][selected_features]
                y_train = self.y1_scaled_cv[:-val_size]
                y_val = self.y1_scaled_cv[-val_size:]
                time_train = self.time_cv.iloc[:-val_size]
                time_test = self.time_cv.iloc[-val_size:]


                if weight_type == "none":
                    sample_weight = None
                elif weight_type == "linear":
                    sample_weight = np.linspace(1.0, 2.0, len(X_train))
                elif weight_type == "exponential":
                    sample_weight = np.exp(np.linspace(0, 1, len(X_train)))
                elif weight_type == "manual":
                    date_weight_labels = {
                        2015: 2,
                        2016: 1,
                        2017: 1.5,
                        2018: 1
                    }
                    sample_weight = pd.to_datetime(time_train).apply(lambda x: date_weight_labels[
                        (x.year)
                    ])

                model = XGBRegressor(**params)
                model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_val, y_val)],
                    sample_weight=sample_weight,
                    verbose=False
                )

                y_pred_train = model.predict(X_train)
                y_pred_val = model.predict(X_val)
                y_pred_train_rescaled = self.scaler_y.inverse_transform(pd.DataFrame(y_pred_train))
                y_pred_val_rescaled = self.scaler_y.inverse_transform(pd.DataFrame(y_pred_val))
                y_train_rescaled = self.y1.iloc[:-(self.test_size + val_size)]
                y_val_rescaled = self.y1.iloc[-(self.test_size + val_size):-self.test_size]

                rmse_train = np.sqrt(mean_squared_error(y_train_rescaled, y_pred_train_rescaled))
                rmse_val = np.sqrt(mean_squared_error(y_val_rescaled, y_pred_val_rescaled))
                train_rmses.append(float(rmse_train))
                val_rmses.append(float(rmse_val))

                feats_importance.append(
                    {k: float(v) for k, v in zip(
                        X_train.columns,
                        model.feature_importances_
                    )}
                )

            trial_results.append({
                "params": params,
                "val_rmse_1.0": val_rmses[0],
                # "val_rmse_1.2": val_rmses[1],
                "train_rmse": train_rmses,
                "feats_importance": feats_importance,
                "weight_type": weight_type,
            })
            import os
            import json
            dirpath = DIR_PATH
            if not os.path.exists(dirpath):
                os.makedirs(dirpath)
            with open(f"{dirpath}/xgboost_optuna.json", "w") as f:
                json.dump(trial_results, f, indent=2)

            return val_rmses[0]

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)
        study.trials_dataframe().to_csv(f"{DIR_PATH}/trial.csv")

        self.best_params_xgboost = study.best_params
        self.optuna_results_xgboost = trial_results

        # --- 最終学習用パラメータ整備 ---
        final_params = self.best_params_xgboost.copy()
        weight_type = final_params.pop("weight_type")

        final_model_params = {
            **final_params,
            "objective": "reg:quantileerror",
            "random_state": 42
        }

        # --- 重みの定義 ---
        if weight_type == "none":
            sample_weight = None
        elif weight_type == "linear":
            sample_weight = np.linspace(1.0, 2.0, len(self.X_scaled_cv))
        elif weight_type == "exponential":
            sample_weight = np.exp(np.linspace(0, 1, len(self.X_scaled_cv)))
        elif weight_type == "manual":
            date_weight_labels = {
                2015: 2,
                2016: 1,
                2017: 1.5,
                2018: 1
            }
            sample_weight = pd.to_datetime(self.time_cv).apply(lambda x: date_weight_labels[
                (x.year)
            ][LEARN_START:self.test_size])

        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")

        # --- 最終モデル学習 ---
        self.best_model_xgboost = XGBRegressor(**final_model_params)
        self.best_model_xgboost.fit(
            self.X_scaled_cv[selected_features].iloc[LEARN_START:],
            self.y1_scaled_cv[LEARN_START:],
            sample_weight=sample_weight,
        )

        # --- テスト予測と逆正規化 ---
        self.xgboost_cv_pred_scaled = self.best_model_xgboost.predict(self.X_scaled_cv[selected_features])
        self.xgboost_cv_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.xgboost_cv_pred_scaled))
        ).reshape(-1)

        self.xgboost_test_pred_scaled = self.best_model_xgboost.predict(self.X_scaled_test[selected_features])
        self.xgboost_test_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.xgboost_test_pred_scaled))
        ).reshape(-1)

    def f05__optuna_xgboost_ensemble_separate(self, n_trials=30):
        val_sizes = [int(8760 * r) for r in [1.0]]
        trial_results = []
        selected_features = self.f05_5_select_features()

        def objective(trial):
            # --- モデル個別パラメータ定義 ---
            def get_params(prefix):
                return {
                    "objective": "reg:quantileerror",
                    "eval_metric": "rmse",
                    "learning_rate": trial.suggest_float(f"{prefix}_learning_rate", 0.001, 0.2),
                    "n_estimators": trial.suggest_int(f"{prefix}_n_estimators", 100, 1000),
                    # "n_estimators": trial.suggest_int(f"{prefix}_n_estimators", 2, 4),
                    "max_depth": trial.suggest_int(f"{prefix}_max_depth", 5, 10),
                    "min_child_weight": trial.suggest_int(f"{prefix}_min_child_weight", 1, 10),
                    "gamma": trial.suggest_float(f"{prefix}_gamma", 0.001, 0.1),
                    "subsample": trial.suggest_float(f"{prefix}_subsample", 0.5, 1.0),
                    "colsample_bytree": trial.suggest_float(f"{prefix}_colsample_bytree", 0.5, 1.0),
                    "lambda": trial.suggest_float(f"{prefix}_lambda", 0.001, 1.0),
                    "quantile_alpha": trial.suggest_float(f"{prefix}_quantile_alpha", 0.7, 0.9),
                    "verbosity": 0,
                }

            params_bull = get_params("bull")
            params_all = get_params("all")
            ensemble_weight = trial.suggest_categorical(
                "ensemble_weight",
                [0.5, 1, 2])
            weight_type = trial.suggest_categorical("weight_type", ["none"])

            val_rmses = []

            for val_size in val_sizes:
                X_train = self.X_scaled_cv.iloc[:-val_size][selected_features]
                X_val = self.X_scaled_cv.iloc[-val_size:][selected_features]
                y_train = self.y1_scaled_cv[:-val_size]
                y_val = self.y1_scaled_cv[-val_size:]
                time_train = self.time_cv.iloc[:-val_size]

                # --- 重み設定 ---
                if weight_type == "none":
                    sample_weight = None
                elif weight_type == "linear":
                    sample_weight = np.linspace(1.0, 2.0, len(X_train))
                elif weight_type == "exponential":
                    sample_weight = np.exp(np.linspace(0, 1, len(X_train)))
                elif weight_type == "manual":
                    sample_weight = pd.to_datetime(time_train).apply(lambda x: {
                        2015: 2, 2016: 1.5, 2017: 1.5, 2018: 1
                    }[x.year])

                # --- モデル1（暴落期除外） ---
                indice_bull = [i for i in range(len(X_train)) if i < 8760 or 15330 < i]
                model_bull = XGBRegressor(**params_bull)
                model_bull.fit(
                    X_train.iloc[indice_bull],
                    y_train[indice_bull],
                    sample_weight=None if sample_weight is None else np.array(sample_weight)[indice_bull]
                )

                # --- モデル2（暴落期あり） ---
                model_all = XGBRegressor(**params_all)
                model_all.fit(
                    X_train,
                    y_train,
                    sample_weight=sample_weight
                )

                # --- アンサンブル予測 ---
                y_pred_bull = model_bull.predict(X_val)
                y_pred_all = model_all.predict(X_val)
                y_pred_ensemble = np.average([y_pred_bull, y_pred_all], axis=0, weights=[1, ensemble_weight])

                # --- 評価 ---
                y_val_true = self.scaler_y.inverse_transform(y_val.reshape(-1, 1))
                y_val_pred = self.scaler_y.inverse_transform(y_pred_ensemble.reshape(-1, 1))
                rmse = np.sqrt(mean_squared_error(y_val_true, y_val_pred))
                val_rmses.append(rmse)

            # --- 結果記録 ---
            trial_results.append({
                "params_bull": params_bull,
                "params_all": params_all,
                "ensemble_weight": ensemble_weight,
                "weight_type": weight_type,
                "val_rmse_1.0": val_rmses[0],
            })

            import os, json
            if not os.path.exists(DIR_PATH):
                os.makedirs(DIR_PATH, exist_ok=True)
            with open(f"{DIR_PATH}/xgboost_ensemble_optuna.json", "w") as f:
                json.dump(trial_results, f, indent=2)

            return val_rmses[0]

        # --- Optuna 実行 ---
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)


        self.best_params_xgboost_bull = {
            k.replace("bull_", ""): v for k, v in study.best_params.items() if k.startswith("bull_")
        }
        self.best_params_xgboost_all = {
            k.replace("all_", ""): v for k, v in study.best_params.items() if k.startswith("all_")
        }
        self.best_ensemble_weight = study.best_params["ensemble_weight"]
        self.best_weight_type = study.best_params["weight_type"]
        self.optuna_results_xgboost_ensemble = trial_results

        # --- モデル再学習用: 最終パラメータ ---
        params_bull = {
            **self.best_params_xgboost_bull,
            "objective": "reg:quantileerror",
            "eval_metric": "rmse",
            "random_state": 42
        }
        params_all = {
            **self.best_params_xgboost_all,
            "objective": "reg:quantileerror",
            "eval_metric": "rmse",
            "random_state": 42
        }
        ensemble_weight = self.best_ensemble_weight
        weight_type = self.best_weight_type

        selected_features = self.f05_2_select_features()

        # --- 全体の訓練データとテストデータを用意 ---
        X_train_all = self.X_scaled_cv[selected_features]
        y_train_all = self.y1_scaled_cv
        time_train_all = self.time_cv

        X_test = self.X_scaled_test[selected_features]

        # --- 重み再計算 ---
        if weight_type == "none":
            sample_weight = None
        elif weight_type == "linear":
            sample_weight = np.linspace(1.0, 2.0, len(X_train_all))
        elif weight_type == "exponential":
            sample_weight = np.exp(np.linspace(0, 1, len(X_train_all)))
        elif weight_type == "manual":
            sample_weight = pd.to_datetime(time_train_all).apply(lambda x: {
                2015: 2, 2016: 1, 2017: 1.5, 2018: 1
            }[x.year])
        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")

        # --- 暴落期なしモデル（bull） ---
        indice_bull = [i for i in range(len(X_train_all)) if i < 8760 or 15330 < i]
        self.best_model_xgboost_bull = XGBRegressor(**params_bull)
        self.best_model_xgboost_bull.fit(
            X_train_all.iloc[indice_bull],
            y_train_all[indice_bull],
            sample_weight=None if sample_weight is None else np.array(sample_weight)[indice_bull]
        )

        # --- 暴落期ありモデル（all） ---
        self.best_model_xgboost_all = XGBRegressor(**params_all)
        self.best_model_xgboost_all.fit(
            X_train_all,
            y_train_all,
            sample_weight=sample_weight
        )

        ## cv 範囲
        # --- テスト予測 ---
        pred_bull_scaled = self.best_model_xgboost_bull.predict(X_train_all)
        pred_all_scaled = self.best_model_xgboost_all.predict(X_train_all)
        # --- 加重平均でアンサンブル予測（スケーリング） ---
        cv_size = len(X_train_all)
        pred_ensemble_scaled = np.average(
            [
                self.scaler_y.inverse_transform(
                    pred_bull_scaled.reshape((cv_size, 1))
                    ).reshape(-1),
                self.scaler_y.inverse_transform(
                    pred_all_scaled.reshape((cv_size, 1))
                    ).reshape(-1)
                ], axis=0, weights=[1, ensemble_weight]
        )
        self.xgboost_cv_pred = pred_ensemble_scaled

        ## test 範囲
        # --- テスト予測 ---
        pred_bull_scaled = self.best_model_xgboost_bull.predict(X_test)
        pred_all_scaled = self.best_model_xgboost_all.predict(X_test)
        # --- 加重平均でアンサンブル予測（スケーリング） ---
        test_size = len(X_test)
        pred_ensemble_scaled = np.average(
            [
                self.scaler_y.inverse_transform(
                    pred_bull_scaled.reshape((test_size, 1))
                    ).reshape(-1),
                self.scaler_y.inverse_transform(
                    pred_all_scaled.reshape((test_size, 1))
                    ).reshape(-1)
                ], axis=0, weights=[1, ensemble_weight]
        )
        self.xgboost_test_pred = pred_ensemble_scaled

    def f05__optuna_xgboost_ensemble_year(self, n_trials=30):
        val_sizes = [int(8760 * r) for r in [1.0]]
        trial_results = []
        selected_features = self.f05_5_select_features()

        def objective(trial):
            # --- モデル個別パラメータ定義 ---
            def get_params(prefix):
                return {
                    "objective": "reg:quantileerror",
                    "eval_metric": "rmse",
                    "learning_rate": trial.suggest_float(f"{prefix}_learning_rate", 0.001, 0.2, log=True),
                    "n_estimators": trial.suggest_int(f"{prefix}_n_estimators", 100, 1000),
                    # "n_estimators": trial.suggest_int(f"{prefix}_n_estimators", 2, 4),
                    "max_depth": trial.suggest_int(f"{prefix}_max_depth", 1, 10),
                    "min_child_weight": trial.suggest_int(f"{prefix}_min_child_weight", 1, 10),
                    "gamma": trial.suggest_float(f"{prefix}_gamma", 0.001, 0.1, log=True),
                    "subsample": trial.suggest_float(f"{prefix}_subsample", 0.5, 1.0),
                    "colsample_bytree": trial.suggest_float(f"{prefix}_colsample_bytree", 0.1, 1.0),
                    "lambda": trial.suggest_float(f"{prefix}_lambda", 0.001, 1.0, log=True),
                    "quantile_alpha": trial.suggest_float(f"{prefix}_quantile_alpha", 0.7, 0.9),
                    "verbosity": 0,
                }
            params_1 = get_params("1")
            params_2 = get_params("2")
            params_3 = get_params("3")
            ensemble_weight_1 = trial.suggest_float(
                "ensemble_weight_1", 1, 10)

            ensemble_weight_2 = trial.suggest_float(
                "ensemble_weight_2", 1, 10)
            weight_type = trial.suggest_categorical("weight_type", ["none"])

            val_rmses = []

            for val_size in val_sizes:
                X_train = self.X_scaled_cv.iloc[:-val_size][selected_features]
                X_val = self.X_scaled_cv.iloc[-val_size:][selected_features]
                y_train = self.y1_scaled_cv[:-val_size]
                y_val = self.y1_scaled_cv[-val_size:]
                time_train = self.time_cv.iloc[:-val_size]

                # --- 重み設定 ---
                if weight_type == "none":
                    sample_weight = None
                elif weight_type == "linear":
                    sample_weight = np.linspace(1.0, 2.0, len(X_train))
                elif weight_type == "exponential":
                    sample_weight = np.exp(np.linspace(0, 1, len(X_train)))
                elif weight_type == "manual":
                    sample_weight = pd.to_datetime(time_train).apply(lambda x: {
                        2015: 2, 2016: 1.5, 2017: 1.5, 2018: 1
                    }[x.year])

                # --- モデル1（2015年範囲を除外） ---
                indice_1 = time_train.apply(lambda x: x.year != 2015)
                model_1 = XGBRegressor(**params_1)
                model_1.fit(
                    X_train[indice_1],
                    y_train[indice_1],
                    sample_weight=None if sample_weight is None else np.array(sample_weight)[indice_1]
                )

                # --- モデル2（2016年範囲を除外） ---
                indice_2 = time_train.apply(lambda x: x.year != 2016)
                model_2 = XGBRegressor(**params_2)
                model_2.fit(
                    X_train[indice_2],
                    y_train[indice_2],
                    sample_weight=None if sample_weight is None else np.array(sample_weight)[indice_2]
                )
                # --- モデル3（2015, 2016年範囲） ---
                model_3 = XGBRegressor(**params_3)
                model_3.fit(
                    X_train, # .iloc[indice_3],
                    y_train, #[indice_3],
                    sample_weight=None
                )

                # --- アンサンブル予測 ---
                y_pred_store = [
                    model.predict(X_val) for model in [model_1, model_2, model_3]
                ]
                y_pred_ensemble = np.average(y_pred_store, axis=0, weights=[
                    [1]*val_size,
                    [ensemble_weight_1]*val_size,
                    [ensemble_weight_2]*val_size
                    ])

                # --- 評価 ---
                y_val_true = self.scaler_y.inverse_transform(y_val.reshape(-1, 1))
                y_val_pred = self.scaler_y.inverse_transform(y_pred_ensemble.reshape(-1, 1))
                rmse = np.sqrt(mean_squared_error(y_val_true, y_val_pred))
                val_rmses.append(rmse)

            # --- 結果記録 ---
            trial_results.append({
                "params_1": params_1,
                "params_2": params_2,
                "params_3": params_3,
                "ensemble_weight_1": ensemble_weight_1,
                "ensemble_weight_2": ensemble_weight_2,
                "weight_type": weight_type,
                "val_rmse_1.0": val_rmses[0],
            })

            import os, json
            if not os.path.exists(DIR_PATH):
                os.makedirs(DIR_PATH, exist_ok=True)
            with open(f"{DIR_PATH}/xgboost_ensemble_optuna.json", "w") as f:
                json.dump(trial_results, f, indent=2)

            return val_rmses[0]

        # --- Optuna 実行 ---
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)

        study.trials_dataframe().to_csv(f"{DIR_PATH}/trial.csv")

        self.best_params_xgboost_1 = {
            k.replace("1_", ""): v for k, v in study.best_params.items() if k.startswith("1_")
        }
        self.best_params_xgboost_2 = {
            k.replace("2_", ""): v for k, v in study.best_params.items() if k.startswith("2_")
        }
        self.best_params_xgboost_3 = {
            k.replace("3_", ""): v for k, v in study.best_params.items() if k.startswith("3_")
        }
        self.best_ensemble_weight_1 = study.best_params["ensemble_weight_1"]
        self.best_ensemble_weight_2 = study.best_params["ensemble_weight_2"]
        self.best_weight_type = study.best_params["weight_type"]
        self.optuna_results_xgboost_ensemble = trial_results

        # --- モデル再学習用: 最終パラメータ ---
        params_1 = {
            **self.best_params_xgboost_1,
            "objective": "reg:quantileerror",
            "eval_metric": "rmse",
            "random_state": 42
        }
        params_2 = {
            **self.best_params_xgboost_2,
            "objective": "reg:quantileerror",
            "eval_metric": "rmse",
            "random_state": 42
        }
        params_3 = {
            **self.best_params_xgboost_3,
            "objective": "reg:quantileerror",
            "eval_metric": "rmse",
            "random_state": 42
        }
        ensemble_weight_1 = self.best_ensemble_weight_1
        ensemble_weight_2 = self.best_ensemble_weight_2
        weight_type = self.best_weight_type

        selected_features = self.f05_5_select_features()

        # --- 全体の訓練データとテストデータを用意 ---
        X_train_all = self.X_scaled_cv[selected_features]
        y_train_all = self.y1_scaled_cv
        time_train_all = self.time_cv

        X_test = self.X_scaled_test[selected_features]

        # --- 重み再計算 ---
        if weight_type == "none":
            sample_weight = None
        elif weight_type == "linear":
            sample_weight = np.linspace(1.0, 2.0, len(X_train_all))
        elif weight_type == "exponential":
            sample_weight = np.exp(np.linspace(0, 1, len(X_train_all)))
        elif weight_type == "manual":
            sample_weight = pd.to_datetime(time_train_all).apply(lambda x: {
                2015: 2, 2016: 1, 2017: 1.5, 2018: 1
            }[x.year])
        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")

        # --- モデル1（2015年範囲を除外） ---
        indice_1 = self.time_cv.apply(lambda x: x.year != 2015)
        model_1 = XGBRegressor(**params_1)
        model_1.fit(
            X_train_all[indice_1],
            y_train_all[indice_1],
            sample_weight=None if sample_weight is None else np.array(sample_weight)[indice_1]
        )

        # --- モデル2（2016年範囲を除外） ---
        indice_2 = self.time_cv.apply(lambda x: x.year != 2016)
        model_2 = XGBRegressor(**params_2)
        model_2.fit(
            X_train_all[indice_2],
            y_train_all[indice_2],
            sample_weight=None if sample_weight is None else np.array(sample_weight)[indice_2]
        )
        # --- モデル3（2015, 2016年範囲） ---
        model_3 = XGBRegressor(**params_3)
        model_3.fit(
            X_train_all, # .iloc[indice_3],
            y_train_all, #[indice_3],
            sample_weight=None
        )

        # --- アンサンブル予測 cv範囲 ---
        y_pred_store = [
            model.predict(X_train_all) for model in [model_1, model_2, model_3]
        ]
        all_size = len(X_train_all)
        y_pred_ensemble_cv = np.average(y_pred_store, axis=0, weights=[
            [1]*all_size,
            [ensemble_weight_1]*all_size,
            [ensemble_weight_2]*all_size
            ])
        self.y_pred_ensemble_cv_rescaled = self.scaler_y.inverse_transform(
            y_pred_ensemble_cv.reshape((all_size, 1))
        )

        # --- アンサンブル予測 test範囲 ---
        y_pred_store = [
            model.predict(X_test) for model in [model_1, model_2, model_3]
        ]
        test_size = len(X_test)
        y_pred_ensemble_test = np.average(y_pred_store, axis=0, weights=[
            [1]*test_size,
            [ensemble_weight_1]*test_size,
            [ensemble_weight_2]*test_size
            ])
        self.y_pred_ensemble_test_rescaled = self.scaler_y.inverse_transform(
            y_pred_ensemble_test.reshape((test_size, 1))
        )

    def f05__optuna_xgboost_ensemble_year_log(self, n_trials=30):
        val_sizes = [int(8760 * r) for r in [1.0]]
        trial_results = []
        selected_features = self.f05_5_select_features()

        def objective(trial):
            # --- モデル個別パラメータ定義 ---
            def get_params(prefix):
                return {
                    "objective": "reg:quantileerror",
                    "eval_metric": "rmse",
                    "learning_rate": trial.suggest_float(f"{prefix}_learning_rate", 0.001, 0.2, log=True),
                    "n_estimators": trial.suggest_int(f"{prefix}_n_estimators", 100, 1000),
                    # "n_estimators": trial.suggest_int(f"{prefix}_n_estimators", 2, 4),
                    "max_depth": trial.suggest_int(f"{prefix}_max_depth", 1, 10),
                    "min_child_weight": trial.suggest_int(f"{prefix}_min_child_weight", 1, 10),
                    "gamma": trial.suggest_float(f"{prefix}_gamma", 0.001, 0.1, log=True),
                    "subsample": trial.suggest_float(f"{prefix}_subsample", 0.5, 1.0),
                    "colsample_bytree": trial.suggest_float(f"{prefix}_colsample_bytree", 0.1, 1.0),
                    "lambda": trial.suggest_float(f"{prefix}_lambda", 0.001, 1.0, log=True),
                    "quantile_alpha": trial.suggest_float(f"{prefix}_quantile_alpha", 0.7, 0.9),
                    "verbosity": 0,
                }
            params_1 = get_params("1")
            params_2 = get_params("2")
            params_3 = get_params("3")
            ensemble_weight_1 = trial.suggest_float(
                "ensemble_weight_1", 1, 10)

            ensemble_weight_2 = trial.suggest_float(
                "ensemble_weight_2", 1, 10)
            weight_type = trial.suggest_categorical("weight_type", ["none"])

            val_rmses = []

            for val_size in val_sizes:



                X_train = self.X_scaled_cv.iloc[:-val_size][selected_features]
                X_val = self.X_scaled_cv.iloc[-val_size:][selected_features]
                y_train = self.y1_scaled_cv[:-val_size]
                y_val = self.y1_scaled_cv[-val_size:]
                time_train = self.time_cv.iloc[:-val_size]

                # yを対数変換
                y_train = np.log(y_train)


                # --- 重み設定 ---
                if weight_type == "none":
                    sample_weight = None
                elif weight_type == "linear":
                    sample_weight = np.linspace(1.0, 2.0, len(X_train))
                elif weight_type == "exponential":
                    sample_weight = np.exp(np.linspace(0, 1, len(X_train)))
                elif weight_type == "manual":
                    sample_weight = pd.to_datetime(time_train).apply(lambda x: {
                        2015: 2, 2016: 1.5, 2017: 1.5, 2018: 1
                    }[x.year])

                # --- モデル1（2015年範囲を除外） ---
                indice_1 = time_train.apply(lambda x: x.year != 2015)
                model_1 = XGBRegressor(**params_1)
                model_1.fit(
                    X_train[indice_1],
                    y_train[indice_1],
                    sample_weight=None if sample_weight is None else np.array(sample_weight)[indice_1]
                )

                # --- モデル2（2016年範囲を除外） ---
                indice_2 = time_train.apply(lambda x: x.year != 2016)
                model_2 = XGBRegressor(**params_2)
                model_2.fit(
                    X_train[indice_2],
                    y_train[indice_2],
                    sample_weight=None if sample_weight is None else np.array(sample_weight)[indice_2]
                )
                # --- モデル3（2015, 2016年範囲） ---
                model_3 = XGBRegressor(**params_3)
                model_3.fit(
                    X_train, # .iloc[indice_3],
                    y_train, #[indice_3],
                    sample_weight=None
                )

                # --- アンサンブル予測 ---
                y_pred_store = [
                    model.predict(X_val) for model in [model_1, model_2, model_3]
                ]
                y_pred_ensemble = np.average(y_pred_store, axis=0, weights=[
                    [1]*val_size,
                    [ensemble_weight_1]*val_size,
                    [ensemble_weight_2]*val_size
                    ])

                ## y を逆対数変換
                y_pred_ensemble = np.exp(y_pred_ensemble)

                # --- 評価 ---
                y_val_true = self.scaler_y.inverse_transform(y_val.reshape(-1, 1))
                y_val_pred = self.scaler_y.inverse_transform(y_pred_ensemble.reshape(-1, 1))
                rmse = np.sqrt(mean_squared_error(y_val_true, y_val_pred))
                val_rmses.append(rmse)

            # --- 結果記録 ---
            trial_results.append({
                "params_1": params_1,
                "params_2": params_2,
                "params_3": params_3,
                "ensemble_weight_1": ensemble_weight_1,
                "ensemble_weight_2": ensemble_weight_2,
                "weight_type": weight_type,
                "val_rmse_1.0": val_rmses[0],
            })

            import os, json
            if not os.path.exists(DIR_PATH):
                os.makedirs(DIR_PATH, exist_ok=True)
            with open(f"{DIR_PATH}/xgboost_ensemble_optuna.json", "w") as f:
                json.dump(trial_results, f, indent=2)

            return val_rmses[0]

        # --- Optuna 実行 ---
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)

        study.trials_dataframe().to_csv(f"{DIR_PATH}/trial.csv")

        self.best_params_xgboost_1 = {
            k.replace("1_", ""): v for k, v in study.best_params.items() if k.startswith("1_")
        }
        self.best_params_xgboost_2 = {
            k.replace("2_", ""): v for k, v in study.best_params.items() if k.startswith("2_")
        }
        self.best_params_xgboost_3 = {
            k.replace("3_", ""): v for k, v in study.best_params.items() if k.startswith("3_")
        }
        self.best_ensemble_weight_1 = study.best_params["ensemble_weight_1"]
        self.best_ensemble_weight_2 = study.best_params["ensemble_weight_2"]
        self.best_weight_type = study.best_params["weight_type"]
        self.optuna_results_xgboost_ensemble = trial_results

        # --- モデル再学習用: 最終パラメータ ---
        params_1 = {
            **self.best_params_xgboost_1,
            "objective": "reg:quantileerror",
            "eval_metric": "rmse",
            "random_state": 42
        }
        params_2 = {
            **self.best_params_xgboost_2,
            "objective": "reg:quantileerror",
            "eval_metric": "rmse",
            "random_state": 42
        }
        params_3 = {
            **self.best_params_xgboost_3,
            "objective": "reg:quantileerror",
            "eval_metric": "rmse",
            "random_state": 42
        }
        ensemble_weight_1 = self.best_ensemble_weight_1
        ensemble_weight_2 = self.best_ensemble_weight_2
        weight_type = self.best_weight_type

        selected_features = self.f05_5_select_features()

        # --- 全体の訓練データとテストデータを用意 ---
        X_train_all = self.X_scaled_cv[selected_features]
        y_train_all = self.y1_scaled_cv
        time_train_all = self.time_cv

        ## yを対数変換
        y_train_all = np.log(y_train_all)

        X_test = self.X_scaled_test[selected_features]

        # --- 重み再計算 ---
        if weight_type == "none":
            sample_weight = None
        elif weight_type == "linear":
            sample_weight = np.linspace(1.0, 2.0, len(X_train_all))
        elif weight_type == "exponential":
            sample_weight = np.exp(np.linspace(0, 1, len(X_train_all)))
        elif weight_type == "manual":
            sample_weight = pd.to_datetime(time_train_all).apply(lambda x: {
                2015: 2, 2016: 1, 2017: 1.5, 2018: 1
            }[x.year])
        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")

        # --- モデル1（2015年範囲を除外） ---
        indice_1 = self.time_cv.apply(lambda x: x.year != 2015)
        model_1 = XGBRegressor(**params_1)
        model_1.fit(
            X_train_all[indice_1],
            y_train_all[indice_1],
            sample_weight=None if sample_weight is None else np.array(sample_weight)[indice_1]
        )

        # --- モデル2（2016年範囲を除外） ---
        indice_2 = self.time_cv.apply(lambda x: x.year != 2016)
        model_2 = XGBRegressor(**params_2)
        model_2.fit(
            X_train_all[indice_2],
            y_train_all[indice_2],
            sample_weight=None if sample_weight is None else np.array(sample_weight)[indice_2]
        )
        # --- モデル3（2015, 2016年範囲） ---
        model_3 = XGBRegressor(**params_3)
        model_3.fit(
            X_train_all, # .iloc[indice_3],
            y_train_all, #[indice_3],
            sample_weight=None
        )

        # --- アンサンブル予測 cv範囲 ---
        y_pred_store = [
            model.predict(X_train_all) for model in [model_1, model_2, model_3]
        ]
        all_size = len(X_train_all)
        y_pred_ensemble_cv = np.average(y_pred_store, axis=0, weights=[
            [1]*all_size,
            [ensemble_weight_1]*all_size,
            [ensemble_weight_2]*all_size
            ])

        # y の対数逆変換
        y_pred_ensemble_cv = np.exp(y_pred_ensemble_cv)
        self.y_pred_ensemble_cv_rescaled = self.scaler_y.inverse_transform(
            y_pred_ensemble_cv.reshape((all_size, 1))
        )

        # --- アンサンブル予測 test範囲 ---
        y_pred_store = [
            model.predict(X_test) for model in [model_1, model_2, model_3]
        ]
        test_size = len(X_test)
        y_pred_ensemble_test = np.average(y_pred_store, axis=0, weights=[
            [1]*test_size,
            [ensemble_weight_1]*test_size,
            [ensemble_weight_2]*test_size
            ])

        # y の対数逆変換
        y_pred_ensemble_test = np.exp(y_pred_ensemble_test)

        self.y_pred_ensemble_test_rescaled = self.scaler_y.inverse_transform(
            y_pred_ensemble_test.reshape((test_size, 1))
        )

    def f05__optuna_xgboost_ensemble_non_separate(self, n_trials=30):
        val_sizes = [int(8760 * r) for r in [1.0]]
        trial_results = []
        selected_features = self.f05_6_select_features()

        def objective(trial):
            def get_params(prefix):
                return {
                    "objective": "reg:quantileerror",
                    "eval_metric": "rmse",
                    "learning_rate": trial.suggest_float(f"{prefix}_learning_rate", 0.001, 0.2),
                    "n_estimators": trial.suggest_int(f"{prefix}_n_estimators", 10, 200, log=True),
                    "max_depth": trial.suggest_int(f"{prefix}_max_depth", 5, 10),
                    "min_child_weight": trial.suggest_int(f"{prefix}_min_child_weight", 1, 10),
                    "gamma": trial.suggest_float(f"{prefix}_gamma", 0.001, 0.1),
                    "subsample": trial.suggest_float(f"{prefix}_subsample", 0.5, 1.0),
                    "colsample_bytree": trial.suggest_float(f"{prefix}_colsample_bytree", 0.5, 1.0),
                    "lambda": trial.suggest_float(f"{prefix}_lambda", 0.001, 1.0),
                    "quantile_alpha": trial.suggest_float(f"{prefix}_quantile_alpha", 0.7, 0.9),
                    "verbosity": 0,
                }

            params_bull = get_params("bull")
            params_all = get_params("all")
            ensemble_weight = trial.suggest_categorical("ensemble_weight", [0.5, 1, 2])
            weight_type = trial.suggest_categorical("weight_type", ["none"])

            val_rmses = []

            for val_size in val_sizes:
                X_train = self.X_scaled_cv.iloc[:-val_size][selected_features]
                X_val = self.X_scaled_cv.iloc[-val_size:][selected_features]
                y_train = self.y1_scaled_cv[:-val_size]
                y_val = self.y1_scaled_cv[-val_size:]
                time_train = self.time_cv.iloc[:-val_size]

                if weight_type == "none":
                    sample_weight = None
                elif weight_type == "linear":
                    sample_weight = np.linspace(1.0, 2.0, len(X_train))
                elif weight_type == "exponential":
                    sample_weight = np.exp(np.linspace(0, 1, len(X_train)))
                elif weight_type == "manual":
                    sample_weight = pd.to_datetime(time_train).apply(lambda x: {
                        2015: 2, 2016: 1.5, 2017: 1.5, 2018: 1
                    }[x.year])

                # --- モデル1（全期間） ---
                model_bull = XGBRegressor(**params_bull)
                model_bull.fit(X_train, y_train, sample_weight=sample_weight)

                # --- モデル2（全期間） ---
                model_all = XGBRegressor(**params_all)
                model_all.fit(X_train, y_train, sample_weight=sample_weight)

                y_pred_bull = model_bull.predict(X_val)
                y_pred_all = model_all.predict(X_val)
                y_pred_ensemble = np.average([y_pred_bull, y_pred_all], axis=0, weights=[1, ensemble_weight])

                y_val_true = self.scaler_y.inverse_transform(y_val.reshape(-1, 1))
                y_val_pred = self.scaler_y.inverse_transform(y_pred_ensemble.reshape(-1, 1))
                rmse = np.sqrt(mean_squared_error(y_val_true, y_val_pred))
                val_rmses.append(rmse)

            trial_results.append({
                "params_bull": params_bull,
                "params_all": params_all,
                "ensemble_weight": ensemble_weight,
                "weight_type": weight_type,
                "val_rmse_1.0": val_rmses[0],
            })

            import os, json
            if not os.path.exists(DIR_PATH):
                os.makedirs(DIR_PATH, exist_ok=True)
            with open(f"{DIR_PATH}/xgboost_ensemble_optuna.json", "w") as f:
                json.dump(trial_results, f, indent=2)

            return val_rmses[0]

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)

        self.best_params_xgboost_bull = {
            k.replace("bull_", ""): v for k, v in study.best_params.items() if k.startswith("bull_")
        }
        self.best_params_xgboost_all = {
            k.replace("all_", ""): v for k, v in study.best_params.items() if k.startswith("all_")
        }
        self.best_ensemble_weight = study.best_params["ensemble_weight"]
        self.best_weight_type = study.best_params["weight_type"]
        self.optuna_results_xgboost_ensemble = trial_results

        params_bull = {
            **self.best_params_xgboost_bull,
            "objective": "reg:quantileerror",
            "eval_metric": "rmse",
            "random_state": 42
        }
        params_all = {
            **self.best_params_xgboost_all,
            "objective": "reg:quantileerror",
            "eval_metric": "rmse",
            "random_state": 42
        }
        ensemble_weight = self.best_ensemble_weight
        weight_type = self.best_weight_type

        selected_features = self.f05_2_select_features()
        X_train_all = self.X_scaled_cv[selected_features]
        y_train_all = self.y1_scaled_cv
        time_train_all = self.time_cv
        X_test = self.X_scaled_test[selected_features]

        if weight_type == "none":
            sample_weight = None
        elif weight_type == "linear":
            sample_weight = np.linspace(1.0, 2.0, len(X_train_all))
        elif weight_type == "exponential":
            sample_weight = np.exp(np.linspace(0, 1, len(X_train_all)))
        elif weight_type == "manual":
            sample_weight = pd.to_datetime(time_train_all).apply(lambda x: {
                2015: 2, 2016: 1, 2017: 1.5, 2018: 1
            }[x.year])
        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")

        self.best_model_xgboost_bull = XGBRegressor(**params_bull)
        self.best_model_xgboost_bull.fit(X_train_all, y_train_all, sample_weight=sample_weight)

        self.best_model_xgboost_all = XGBRegressor(**params_all)
        self.best_model_xgboost_all.fit(X_train_all, y_train_all, sample_weight=sample_weight)

        pred_bull_scaled = self.best_model_xgboost_bull.predict(X_train_all)
        pred_all_scaled = self.best_model_xgboost_all.predict(X_train_all)
        cv_size = len(X_train_all)
        pred_ensemble_scaled = np.average(
            [
                self.scaler_y.inverse_transform(pred_bull_scaled.reshape((cv_size, 1))).reshape(-1),
                self.scaler_y.inverse_transform(pred_all_scaled.reshape((cv_size, 1))).reshape(-1)
            ],
            axis=0, weights=[1, ensemble_weight]
        )
        self.xgboost_cv_pred = pred_ensemble_scaled

        pred_bull_scaled = self.best_model_xgboost_bull.predict(X_test)
        pred_all_scaled = self.best_model_xgboost_all.predict(X_test)
        test_size = len(X_test)
        pred_ensemble_scaled = np.average(
            [
                self.scaler_y.inverse_transform(pred_bull_scaled.reshape((test_size, 1))).reshape(-1),
                self.scaler_y.inverse_transform(pred_all_scaled.reshape((test_size, 1))).reshape(-1)
            ],
            axis=0, weights=[1, ensemble_weight]
        )
        self.xgboost_test_pred = pred_ensemble_scaled

    def f05__optuna_ensemble_xgb_nn_ridge(self, n_trials=30):
        from sklearn.neural_network import MLPRegressor
        from sklearn.linear_model import Ridge
        from xgboost import XGBRegressor
        from sklearn.metrics import mean_squared_error

        val_size = 8760
        trial_results = []
        selected_features = self.f05_5_select_features()

        X_train = self.X_scaled_cv.iloc[:-val_size][selected_features]
        X_val = self.X_scaled_cv.iloc[-val_size:][selected_features]
        y_train = self.y1_scaled_cv[:-val_size]
        y_val = self.y1_scaled_cv[-val_size:]

        def objective(trial):
            # --- XGBoost params ---
            params_xgb = {
                "objective": "reg:quantileerror",
                "eval_metric": "rmse",
                "learning_rate": trial.suggest_float("xgb_lr", 0.001, 0.2),
                "n_estimators": trial.suggest_int("xgb_n_estimators", 100, 1000),
                "max_depth": trial.suggest_int("xgb_max_depth", 3, 10),
                "min_child_weight": trial.suggest_int("xgb_min_child_weight", 1, 10),
                "gamma": trial.suggest_float("xgb_gamma", 0.001, 0.1),
                "subsample": trial.suggest_float("xgb_subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("xgb_colsample_bytree", 0.5, 1.0),
                "lambda": trial.suggest_float("xgb_lambda", 0.001, 1.0),
                "quantile_alpha": trial.suggest_float("xgb_quantile_alpha", 0.7, 0.9),
                "verbosity": 0,
            }

            # --- MLP params ---
            hidden_layer_sizes = trial.suggest_categorical("mlp_hidden", [(100,), (200,), (100, 100)])
            alpha_mlp = trial.suggest_float("mlp_alpha", 1e-5, 1e-1, log=True)

            # --- Ridge params ---
            alpha_ridge = trial.suggest_float("ridge_alpha", 0.1, 100.0, log=True)

            # --- Ensemble weights ---
            w_xgb = trial.suggest_float("w_xgb", 0.1, 10, log=True)
            w_mlp = trial.suggest_float("w_mlp", 0.1, 10, log=True)
            w_ridge = 1.0

            # --- Train models ---
            model_xgb = XGBRegressor(**params_xgb)
            model_xgb.fit(X_train, y_train)

            model_mlp = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes,
                                    alpha=alpha_mlp,
                                    max_iter=200,
                                    tol=1e-3,
                                    random_state=1)
            model_mlp.fit(X_train, y_train)

            model_ridge = Ridge(alpha=alpha_ridge)
            model_ridge.fit(X_train, y_train)

            # --- Predict ---
            pred_xgb = model_xgb.predict(X_val)
            pred_mlp = model_mlp.predict(X_val)
            pred_ridge = model_ridge.predict(X_val)

            # pred_ensemble = w_xgb * pred_xgb + w_mlp * pred_mlp + w_ridge * pred_ridge
            pred_ensemble = np.average(
                [
                    pred_xgb.reshape(-1),
                    pred_mlp.reshape(-1),
                    pred_ridge.reshape(-1)
                ], weights=[
                    [w_xgb] * len(val_size),
                    [w_mlp] * len(val_size),
                    [w_ridge] * len(val_size),
                ]
            )

            y_true = self.scaler_y.inverse_transform(y_val.reshape(-1, 1))
            y_pred = self.scaler_y.inverse_transform(pred_ensemble.reshape(-1, 1))
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))

            trial_results.append({
                "params_xgb": params_xgb,
                "mlp_hidden": hidden_layer_sizes,
                "mlp_alpha": alpha_mlp,
                "ridge_alpha": alpha_ridge,
                "w_xgb": w_xgb,
                "w_mlp": w_mlp,
                "w_ridge": w_ridge,
                "rmse": rmse
            })

            return rmse

        # --- Optuna 実行 ---
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)

        # --- 検証結果の保存 ---
        study.trials_dataframe().to_csv(f"{DIR_PATH}/trial.csv")

        # --- 最良モデル再学習 ---
        best = study.best_params
        self.best_params_xgb = {
            k.replace("xgb_", ""): v for k, v in best.items() if k.startswith("xgb_")
        }
        self.best_params_mlp = {
            "hidden_layer_sizes": best["mlp_hidden"],
            "alpha": best["mlp_alpha"]
        }
        self.best_param_ridge = {
            "alpha": best["ridge_alpha"]
        }
        self.best_weights = {
            "xgb": best["w_xgb"],
            "mlp": best["w_mlp"],
            "ridge": 1 - best["w_xgb"] - best["w_mlp"]
        }
        self.optuna_results_ensemble = trial_results

        # --- 最終モデルの学習 ---
        X_all = self.X_scaled_cv[selected_features]
        y_all = self.y1_scaled_cv

        self.model_xgb_final = XGBRegressor(
            **self.best_params_xgb,
            objective="reg:quantileerror",
            eval_metric="rmse",
            verbosity=0,
            random_state=42
        )
        self.model_xgb_final.fit(X_all, y_all)

        self.model_mlp_final = MLPRegressor(
            hidden_layer_sizes=self.best_params_mlp["hidden_layer_sizes"],
            alpha=self.best_params_mlp["alpha"],
            max_iter=200,
            tol=1e-3,
            random_state=42
        )
        self.model_mlp_final.fit(X_all, y_all)

        self.model_ridge_final = Ridge(alpha=self.best_param_ridge["alpha"])
        self.model_ridge_final.fit(X_all, y_all)

        # --- 予測関数 ---
        def predict_ensemble(X):
            pred_xgb = self.model_xgb_final.predict(X)
            pred_mlp = self.model_mlp_final.predict(X)
            pred_ridge = self.model_ridge_final.predict(X)

            pred = np.average(
                [pred_xgb, pred_mlp, pred_ridge, ],
                weights=[
                    self.best_weights["xgb"] * len(X),
                    self.best_weights["mlp"] * len(X),
                    self.best_weights["ridge"] * len(X),
                ]
            )

            return self.scaler_y.inverse_transform(pred.reshape(-1, 1)).flatten()

        self.ensemble_cv_pred = predict_ensemble(X_all)
        self.ensemble_test_pred = predict_ensemble(self.X_scaled_test[selected_features])

    def f05__optuna_ensemble_xgb2_nn(self, n_trials=30):
        from sklearn.neural_network import MLPRegressor
        from xgboost import XGBRegressor
        from sklearn.metrics import mean_squared_error

        val_size = 8760
        trial_results = []
        selected_features = self.f05_5_select_features()

        X_train = self.X_scaled_cv.iloc[:-val_size][selected_features]
        X_val = self.X_scaled_cv.iloc[-val_size:][selected_features]
        y_train = self.y1_scaled_cv[:-val_size]
        y_val = self.y1_scaled_cv[-val_size:]

        def objective(trial):
            # --- XGBoost1 params ---
            params_xgb1 = {
                "objective": "reg:quantileerror",
                "eval_metric": "rmse",
                "learning_rate": trial.suggest_float("xgb1_lr", 0.001, 0.2),
                "n_estimators": trial.suggest_int("xgb1_n_estimators", 100, 1000),
                "max_depth": trial.suggest_int("xgb1_max_depth", 3, 10),
                "min_child_weight": trial.suggest_int("xgb1_min_child_weight", 1, 10),
                "gamma": trial.suggest_float("xgb1_gamma", 0.001, 0.1),
                "subsample": trial.suggest_float("xgb1_subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("xgb1_colsample_bytree", 0.5, 1.0),
                "lambda": trial.suggest_float("xgb1_lambda", 0.001, 1.0),
                "quantile_alpha": trial.suggest_float("xgb1_quantile_alpha", 0.7, 0.9),
                "verbosity": 0,
            }

            # --- XGBoost2 params ---
            params_xgb2 = {
                "objective": "reg:quantileerror",
                "eval_metric": "rmse",
                "learning_rate": trial.suggest_float("xgb2_lr", 0.001, 0.2),
                "n_estimators": trial.suggest_int("xgb2_n_estimators", 100, 1000),
                "max_depth": trial.suggest_int("xgb2_max_depth", 3, 10),
                "min_child_weight": trial.suggest_int("xgb2_min_child_weight", 1, 10),
                "gamma": trial.suggest_float("xgb2_gamma", 0.001, 0.1),
                "subsample": trial.suggest_float("xgb2_subsample", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("xgb2_colsample_bytree", 0.5, 1.0),
                "lambda": trial.suggest_float("xgb2_lambda", 0.001, 1.0),
                "quantile_alpha": trial.suggest_float("xgb2_quantile_alpha", 0.7, 0.9),
                "verbosity": 0,
            }

            # --- MLP params ---
            hidden_layer_sizes = trial.suggest_categorical("mlp_hidden", [(100,), (200,), (100, 100)])
            alpha_mlp = trial.suggest_float("mlp_alpha", 1e-5, 1e-1, log=True)

            # --- Ensemble weights ---
            w_xgb1 = trial.suggest_float("w_xgb1", 0.1, 10, log=True)
            w_xgb2 = trial.suggest_float("w_xgb2", 0.1, 10, log=True)
            w_mlp = trial.suggest_float("w_mlp", 0.1, 10, log=True)

            # --- Train models ---
            model_xgb1 = XGBRegressor(**params_xgb1)
            model_xgb1.fit(X_train, y_train)

            model_xgb2 = XGBRegressor(**params_xgb2)
            model_xgb2.fit(X_train, y_train)

            model_mlp = MLPRegressor(hidden_layer_sizes=hidden_layer_sizes,
                                     alpha=alpha_mlp,
                                     max_iter=200,
                                     tol=1e-3,
                                     random_state=1)
            model_mlp.fit(X_train, y_train)

            # --- Predict ---
            pred_xgb1 = model_xgb1.predict(X_val)
            pred_xgb2 = model_xgb2.predict(X_val)
            pred_mlp = model_mlp.predict(X_val)

            pred_ensemble = np.average(
                [pred_xgb1, pred_xgb2, pred_mlp],
                axis=0,
                weights=[w_xgb1, w_xgb2, w_mlp]
            )

            y_true = self.scaler_y.inverse_transform(y_val.reshape(-1, 1))
            y_pred = self.scaler_y.inverse_transform(pred_ensemble.reshape(-1, 1))
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))

            trial_results.append({
                "params_xgb1": params_xgb1,
                "params_xgb2": params_xgb2,
                "mlp_hidden": hidden_layer_sizes,
                "mlp_alpha": alpha_mlp,
                "w_xgb1": w_xgb1,
                "w_xgb2": w_xgb2,
                "w_mlp": w_mlp,
                "rmse": rmse,
                "pred_xgb1": pred_xgb1.tolist(),
                "pred_xgb2": pred_xgb2.tolist(),
                "pred_mlp": pred_mlp.tolist(),
            })

            return rmse

        # --- Optuna 実行 ---
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials)
        study.trials_dataframe().to_csv(f"{DIR_PATH}/trial.csv")
        self.optuna_results_ensemble = trial_results

        # --- 最良パラメータ取得 ---
        best = study.best_params
        self.best_params_xgb1 = {k.replace("xgb1_", ""): v for k, v in best.items() if k.startswith("xgb1_")}
        self.best_params_xgb2 = {k.replace("xgb2_", ""): v for k, v in best.items() if k.startswith("xgb2_")}
        self.best_params_mlp = {
            "hidden_layer_sizes": best["mlp_hidden"],
            "alpha": best["mlp_alpha"]
        }
        self.best_weights = {
            "xgb1": best["w_xgb1"],
            "xgb2": best["w_xgb2"],
            "mlp": best["w_mlp"]
        }

        # --- モデル再学習（全CV範囲） ---
        X_all = self.X_scaled_cv[selected_features]
        y_all = self.y1_scaled_cv
        X_test = self.X_scaled_test[selected_features]

        self.model_xgb1_final = XGBRegressor(
            **self.best_params_xgb1,
            objective="reg:quantileerror",
            eval_metric="rmse",
            verbosity=0,
            random_state=42
        )
        self.model_xgb1_final.fit(X_all, y_all)

        self.model_xgb2_final = XGBRegressor(
            **self.best_params_xgb2,
            objective="reg:quantileerror",
            eval_metric="rmse",
            verbosity=0,
            random_state=42
        )
        self.model_xgb2_final.fit(X_all, y_all)

        self.model_mlp_final = MLPRegressor(
            hidden_layer_sizes=self.best_params_mlp["hidden_layer_sizes"],
            alpha=self.best_params_mlp["alpha"],
            max_iter=200,
            tol=1e-3,
            random_state=42
        )
        self.model_mlp_final.fit(X_all, y_all)

        # --- 予測関数 ---
        def predict_ensemble(X):
            pred1 = self.model_xgb1_final.predict(X)
            pred2 = self.model_xgb2_final.predict(X)
            pred3 = self.model_mlp_final.predict(X)

            pred = np.average(
                [pred1, pred2, pred3],
                axis=0,
                weights=[
                    self.best_weights["xgb1"],
                    self.best_weights["xgb2"],
                    self.best_weights["mlp"]
                ]
            )
            return self.scaler_y.inverse_transform(pred.reshape(-1, 1)).flatten()

        self.ensemble_cv_pred = predict_ensemble(X_all)
        self.ensemble_test_pred = predict_ensemble(X_test)


    def f05__xgboost_final(self, LEARN_START):

        selected_features = self.f05_2_select_features()
        print(len(selected_features))

        self.best_params_xgboost = {
            "objective": "reg:quantileerror",
            "eval_metric": "rmse",
            "learning_rate": 0.08324564409852317,
            "n_estimators": 890,
            "max_depth": 5,
            "min_child_weight": 2,
            "gamma": 0.04531083526633197,
            "subsample": 0.5701485008207592,
            "colsample_bytree": 0.6134067107054535,
            "lambda": 0.8160003291218816,
            "quantile_alpha": 0.8641939359488741,
            "verbosity": 0,
            "weight_type": "manual"
            }
        self.optuna_results_xgboost = self.best_params_xgboost

        # --- 最終学習用パラメータ整備 ---
        final_params = self.best_params_xgboost.copy()
        weight_type = final_params.pop("weight_type")

        final_model_params = {
            **final_params,
            "objective": "reg:quantileerror",
            "random_state": 42
        }

        # --- 重みの定義 ---
        if weight_type == "none":
            sample_weight = None
        elif weight_type == "linear":
            sample_weight = np.linspace(1.0, 2.0, len(self.X_scaled_cv))
        elif weight_type == "exponential":
            sample_weight = np.exp(np.linspace(0, 1, len(self.X_scaled_cv)))
        elif weight_type == "manual":
            date_weight_labels = {
                2015: 2,
                2016: 1,
                2017: 1.5,
                2018: 1
            }
            sample_weight = pd.to_datetime(self.time_cv).apply(lambda x: date_weight_labels[
                (x.year)
            ]).tolist()

        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")

        # --- 最終モデル学習 ---
        self.best_model_xgboost = XGBRegressor(**final_model_params)
        self.best_model_xgboost.fit(
            self.X_scaled_cv[selected_features].iloc[LEARN_START:],
            self.y1_scaled_cv[LEARN_START:],
            sample_weight=sample_weight[LEARN_START:],
        )

        # --- テスト予測と逆正規化 ---
        self.xgboost_cv_pred_scaled = self.best_model_xgboost.predict(self.X_scaled_cv[selected_features])
        self.xgboost_cv_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.xgboost_cv_pred_scaled))
        ).reshape(-1)

        self.xgboost_test_pred_scaled = self.best_model_xgboost.predict(self.X_scaled_test[selected_features])
        self.xgboost_test_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.xgboost_test_pred_scaled))
        ).reshape(-1)

    def f04_01_crt_selected_feats(self):
        import json

        m_val = np.load(f"{DIR_PATH}/m_val.npy")
        with open(f"{DIR_PATH}/feats_selected.json", "r") as f:
            feats_selected_store = json.load(f)
        best_alpha_id = np.argmin(np.mean(m_val, axis=1))

        features_list = [set(fs) for fs in feats_selected_store[best_alpha_id]]

        features_set_list = [set(fs) for fs in features_list]
        features_selected = set()
        for fs in features_set_list:
            features_selected = features_selected or fs

        return np.sort(list(features_selected)).tolist()

    def f99__data_store(self):
        import os
        import json
        dirpath = DIR_PATH
        if not os.path.exists(dirpath):
            os.makedirs(dirpath)
        np.save(f'{dirpath}/m_train', np.array(self.m_train))
        np.save(f'{dirpath}/m_val', np.array(self.m_val))
        with open(f"{dirpath}/feats_selected.json", "w") as f:
            json.dump(self.features, f, indent=2)

    def f98__data_store(self):
        import os
        import json
        dirpath = DIR_PATH
        if not os.path.exists(dirpath):
            os.makedirs(dirpath)
        with open(f"{dirpath}/catboost_optuna.json", "w") as f:
            json.dump(self.optuna_results_catboost, f, indent=2)

        # 予測結果の出力
        np.save(
            f"{DIR_PATH}/y_pred_cv_rescaled",
            self.catboost_cv_pred
        )
        np.save(
            f"{DIR_PATH}/y_pred_test_rescaled",
            self.catboost_test_pred
        )
    def f98__data_store_xgboost(self):
        dirpath = DIR_PATH
        if not os.path.exists(dirpath):
            os.makedirs(dirpath)

        # 予測結果の出力
        np.save(
            f"{DIR_PATH}/y_pred_cv_rescaled",
            self.xgboost_cv_pred
        )
        np.save(
            f"{DIR_PATH}/y_pred_test_rescaled",
            self.xgboost_test_pred
        )

    def f98__data_store_ens(self):
        dirpath = DIR_PATH
        if not os.path.exists(dirpath):
            os.makedirs(dirpath)

        # 予測結果の出力
        np.save(
            f"{DIR_PATH}/y_pred_cv_rescaled",
            self.ensemble_cv_pred
        )
        np.save(
            f"{DIR_PATH}/y_pred_test_rescaled",
            self.ensemble_test_pred
        )


    def f98__data_store_xgboost_ens(self):
        dirpath = DIR_PATH
        if not os.path.exists(dirpath):
            os.makedirs(dirpath)

        # 予測結果の出力
        np.save(
            f"{DIR_PATH}/y_pred_cv_rescaled",
            self.y_pred_ensemble_cv_rescaled
        )
        np.save(
            f"{DIR_PATH}/y_pred_test_rescaled",
            self.y_pred_ensemble_test_rescaled
        )


    def f97__data_store(self):
        import os
        import json
        dirpath = DIR_PATH
        if not os.path.exists(dirpath):
            os.makedirs(dirpath)

        path = f"{dirpath}/y_pred_rescaled"
        np.save(
            path, self.y_pred_test_rescaled
        )


if __name__ == "__main__":
    instance = F()
    instance.f02__scalers()
    # instance.f03__cross_validation_lasso()
    # instance.f04__optuna_catboost(n_trials=20)
    # instance.f05__optuna_catboost_RFE(n_trials=20)
    # instance.f05__catboost_final()
    instance.f05__optuna_xgboost_RFE(n_trials=20)
    # instance.f05__xgboost_final(LEARN_START=8760)
    # instance.f05__optuna_ensemble_xgb2_nn(n_trials=10)
    # instance.f05__optuna_xgboost_ensemble_year_log(n_trials=20)
    # instance.f05__optuna_xgboost_ensemble_non_separate(n_trials=20)
    # instance.f06__optuna_nn(n_trials=1)
    # instance.f05__crt_y_test()
    # instance.f99__data_store()
    instance.f98__data_store_xgboost()
    # instance.f98__data_store_ens()
    # instance.f98__data_store_xgboost_ens()
    # instance.f98__data_store()
    # instance.f97__data_store()