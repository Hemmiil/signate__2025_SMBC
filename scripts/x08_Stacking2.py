import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from x05_SelectFeat import F
from sklearn.preprocessing import RobustScaler
import optuna
import time
from sklearn.metrics import mean_squared_error
NUM_COL_IMP = 50
N_PCA = 2
IMP_THRESHOLD = 1e-5

META_TRAIN_SIZE = 8760
META_VALSIZE = 4380//2
timestamp = time.strftime("%m%d%H%M")
DIR_PATH = f"data/07_Stack/{timestamp}"


class StackingModel():
    def __init__(self):
        self.f02_2_select_features()
        self.f01__get_data()
        self.test_size = 8760

        self.y_02_pred_m1, self.y_02_pred_m2 = None, None
        self.y_test_pred_m1, self.y_test_pred_m2 = None, None
        self.pre_learning = False
        keys = ["cat_m1", "cat_m2", "xg_m1"]
        self.base_models = keys

    def f01__get_data(self):
        df = pd.read_csv("data/train_feat4.csv") #.iloc[:-8760]
        print(len(df.columns))
        self.X = df.drop(["price_actual", 'time', 'f07__datetime'],
        axis="columns")[self.select_features]
        print(len(self.X.columns))
        self.y1 = df[["price_actual"]]

    def f02_2_select_features(self):
        # cv と test で分布が異なる特徴量を削除。詳細はnote/n12.ipynb
        import json
        with open(
            "data/05_catboostCV/06200651/catboost_optuna.json", "r"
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
        self.select_features = ret_feats

        return ret_feats

    def f02__scalers(self):
        self.scaler_x = RobustScaler()
        self.scaler_y = RobustScaler()

        self.scaler_x.fit(self.X.iloc[:-8760])

        X_scaled = pd.DataFrame(
            self.scaler_x.transform(self.X), columns=self.X.columns
        )
        self.y1_scaled_cv = self.scaler_y.fit_transform(self.y1.iloc[:-self.test_size])
        self.X_scaled_cv = X_scaled.iloc[:-self.test_size]

        self.X_scaled_test = X_scaled.iloc[-self.test_size:]

        self.X_train, self.X_test = self.X_scaled_cv[self.f02_2_select_features()], self.X_scaled_test
        self.y_train = self.y1_scaled_cv

    def f03__data_split_1(self):
        # データ加工
        # l_01, l_02_01, l_02_02 = 8760, 4380, 4380


        X_01 = self.X_train.iloc[:-(META_TRAIN_SIZE)]
        X_02 = self.X_train.iloc[-(META_TRAIN_SIZE):]

        y_01 = self.y_train[:-(META_TRAIN_SIZE)]
        y_02 = self.y_train[-(META_TRAIN_SIZE):]

        self.X_01, self.X_02 = X_01, X_02
        self.y_01, self.y_02 = y_01, y_02

    def f04_models_learning(self):
        self.pre_learning = True
        def f_weight_type(X_length, weight_type):
            # 重みの生成
            if weight_type == "none":
                sample_weight = None
            elif weight_type == "linear":
                sample_weight = np.linspace(1.0, 2.0, X_length)
            elif weight_type == "exponential":
                sample_weight = np.exp(np.linspace(0, 1, X_length))
            return sample_weight

        params = {
            "cat_m1": {
                "objective": f"Quantile:alpha=0.6",
                'grow_policy':'Depthwise',
                'leaf_estimation_method':'Exact',
                'learning_rate':0.1,
                'n_estimators':800,
                # 'n_estimators':2,
                'depth':6,
                'l2_leaf_reg':4,
                'random_strength':0.75,
                'bagging_temperature':0.5,
                'min_data_in_leaf':50,
                'leaf_estimation_iterations':5,
                'logging_level':'Silent',
            },
            "cat_m2": {
                "objective": f"Quantile:alpha=0.8",
                'grow_policy':'Depthwise',
                'leaf_estimation_method':'Exact',
                'learning_rate':0.05,
                'n_estimators':350,
                # 'n_estimators':2,
                'depth':8,
                'l2_leaf_reg':2.0,
                'random_strength':0,
                'bagging_temperature':0,
                'min_data_in_leaf':100,
                'leaf_estimation_iterations':5,
                'logging_level':'Silent',
            },
            "xg_m1": {
                "objective": "reg:quantileerror",
                "eval_metric": "rmse",
                "learning_rate": 0.11212488504301711,
                "n_estimators": 195,
                # "n_estimators": 2,
                "max_depth": 5,
                "min_child_weight": 6,
                "gamma": 0.028095090935858436,
                "subsample": 0.9090574606246491,
                "colsample_bytree": 0.8327453066216889,
                "lambda": 0.9212734058435806,
                "quantile_alpha": 0.8153884617477335,
                "verbosity": 0
            },
        }

        early_stops = {
            "cat_m1": 20,
            "cat_m2": 100
        }

        weight_types = {
            "cat_m1": "none",
            "cat_m2": "linear",
            "xg_m1": "exponential",
        }

        keys = ["cat_m1", "cat_m2", "xg_m1"]
        self.base_models = keys

        models_validation = {
            "cat_m1": CatBoostRegressor(**params["cat_m1"]),
            "cat_m2": CatBoostRegressor(**params["cat_m2"]),
            "xg_m1": XGBRegressor(**params["xg_m1"]),
        }
        y_stack_02 = {key: [] for key in keys}
        y_stack_test = {key: [] for key in keys}
        for key in keys:
            print(f"{key} pre-learning start")
            if key.split("_")[0] == "cat":
                models_validation[key].fit(
                    self.X_01,
                    self.y_01,
                    sample_weight=f_weight_type(len(self.X_01), weight_types[key]),
                    early_stopping_rounds=early_stops[key],
                )
                print(f"{key} pre-learning end")
                y_stack_02[key] = models_validation[key].predict(self.X_02)

                y_stack_test[key] = models_validation[key].predict(self.X_test)
            else:
                models_validation[key].fit(
                    self.X_01,
                    self.y_01,
                    sample_weight=f_weight_type(len(self.X_01), weight_types[key]),
                )
                print(f"{key} pre-learning end")
                y_stack_02[key] = models_validation[key].predict(self.X_02)
                y_stack_test[key] = models_validation[key].predict(self.X_test)
        self.y_stack_02 = y_stack_02
        self.y_stack_test = y_stack_test
        self.f_s_01()

    def f05_stack(self):
        # データ スタッキング
        ## 特徴量エンジニアリング
        if self.pre_learning == False:
            self.y_stack_02 = {}
            self.y_stack_test = {}
            for key in self.base_models:
                self.y_stack_02[key] = np.load(f"data/07_stack/06261343/X_train_pred_{key}.npy")
                self.y_stack_test[key] = np.load(f"data/07_stack/06261343/X_test_pred_{key}.npy")

        cols = [f"n14_{key}" for key in self.base_models]
        def f01_add_lag(df):
            df_lag = df.copy()
            lags = [3, 12, 24, 48]
            for col in cols:
                for lag in lags:
                    df_lag[f'f01__lag_{col}_{lag}'] = df_lag[col].shift(lag)
            return df_lag
        def f02_add_movingaverage(df):
            df_ma = df.copy()
            windows = [3, 12, 24, 48]
            for col in cols:
                for window in windows:
                    df_ma[f'f02__ma_{col}_{window}'] = df_ma[col].rolling(window=window).mean()
            return df_ma
        def f03_square(df):
            for col in cols:
                df[f"f03__square_{col}"] = df[col]**2
            return df

        X_02_stack = self.X_02.copy()
        for key in self.base_models:
            y_02 = self.y_stack_02[key]
            X_02_stack[f"n14_{key}"] = y_02

        X_test_stack = self.X_test.copy()
        for key in self.base_models:
            y_test = self.y_stack_test[key]
            X_test_stack[f"n14_{key}"] = y_test

        X_stack = pd.concat(
            [X_02_stack, X_test_stack], axis="index"
        )

        # functions = [
        #    f01_add_lag, f02_add_movingaverage, f03_square
        #]
        functions = [f01_add_lag]
        for function in (functions):
            X_stack = function(X_stack)

        X_02_stack = X_stack.iloc[48:-self.test_size]
        X_test_stack = X_stack.iloc[-self.test_size:]

        self.X_02_stack = X_02_stack
        self.X_test_stack = X_test_stack

        self.y_02_stack = self.y_02[48:]

        print(
            list(map(len, [
                self.X_02_stack, self.X_test_stack, self.y_02_stack
            ]))
        )

    def f06__optuna_metamodel(self, n_trials=30):
        # モデル群の定義・学習
        val_sizes = [int(META_VALSIZE * r) for r in [1.0]]

        trial_results = []

        def objective(trial):
            params = {
                "objective": f"Quantile:alpha={trial.suggest_float('Quantile:alpha',0.1,0.6)}",
                'grow_policy':'Depthwise',
                'leaf_estimation_method':'Exact',
                'learning_rate':trial.suggest_float('learning_rate',1e-5,1e-2, log=True),
                'n_estimators':trial.suggest_int('n_estimators',100,1000),
                # 'n_estimators':trial.suggest_int('n_estimators',1,3),
                'depth':trial.suggest_int('depth',6,10),
                'l2_leaf_reg':trial.suggest_float('l2_leaf_reg',1.0,5.0),
                'random_strength':trial.suggest_float('random_strength',0.1,1.0),
                'bagging_temperature':trial.suggest_float('bagging_temperature',0.1,1.0),
                'min_data_in_leaf':trial.suggest_int('min_data_in_leaf',10,100),
                'leaf_estimation_iterations':5,
                # 'num_leaves':trial.suggest_int('num_leaves',30,60),
                'logging_level':'Silent',
            }
            early_stop = trial.suggest_int("early_stopping_rounds", 2, 100)
            weight_type = trial.suggest_categorical("weight_type", ["none", "linear", "exponential"])

            train_rmses = []
            val_rmses = []
            feats_importance = []

            for val_size in val_sizes:
                X_train = self.X_02_stack.iloc[:-val_size]
                X_val = self.X_02_stack.iloc[-val_size:]
                y_train = self.y_02_stack[:-val_size]
                y_val = self.y_02_stack[-val_size:]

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

                # 逆変換
                y_pred_train_rescaled = self.scaler_y.inverse_transform(pd.DataFrame(y_pred_train))
                y_pred_val_rescaled = self.scaler_y.inverse_transform(pd.DataFrame(y_pred_val))
                y_train_rescaled = self.scaler_y.inverse_transform(self.y_02_stack[:-val_size])
                y_val_rescaled = self.scaler_y.inverse_transform(self.y_02_stack[-val_size:])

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
                # "val_rmse_1.2": val_rmses[1],
                "train_rmse": train_rmses,
                "early_stopping": early_stop,
                "feats_importance": feats_importance,
                "weight_type": weight_type,
            })
            import os
            import json
            dirpath = DIR_PATH
            if not os.path.exists(dirpath):
                os.makedirs(dirpath)
            with open(f"{dirpath}/metamodel_optuna.json", "w") as f:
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
            sample_weight = np.linspace(1.0, 2.0, len(self.X_02_stack))
        elif weight_type == "exponential":
            sample_weight = np.exp(np.linspace(0, 1, len(self.X_02_stack)))
        else:
            raise ValueError(f"Unknown weight_type: {weight_type}")


        # --- 最終モデル学習 ---
        self.best_model_catboost = CatBoostRegressor(**final_model_params)
        self.best_model_catboost.fit(
            self.X_02_stack,
            self.y_02_stack,
            sample_weight=sample_weight,
            early_stopping_rounds=early_stopping,
        )

        # --- テスト予測と逆正規化 ---
        self.catboost_02_pred_scaled = self.best_model_catboost.predict(self.X_02_stack)
        self.catboost_02_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.catboost_02_pred_scaled))
        ).reshape(-1)

        self.catboost_test_pred_scaled = self.best_model_catboost.predict(self.X_test_stack)
        self.catboost_test_pred = np.array(
            self.scaler_y.inverse_transform(pd.DataFrame(self.catboost_test_pred_scaled))
        ).reshape(-1)

        self.f_s_02()


    def f_s_01(self):
        import os
        if not os.path.exists(DIR_PATH):
            os.makedirs(DIR_PATH)
        keys = self.base_models
        for key in keys:
            np.save(
                f"{DIR_PATH}/X_train_pred_{key}",
                self.y_stack_02[key],
                allow_pickle=True
            )
            np.save(
                f"{DIR_PATH}/X_test_pred_{key}",
                self.y_stack_test[key],
                allow_pickle=True
            )

    def f_s_02(self):

        # 予測結果の出力
        np.save(
            f"{DIR_PATH}/y_pred_cv_rescaled",
            self.catboost_02_pred
        )
        np.save(
            f"{DIR_PATH}/y_pred_test_rescaled",
            self.catboost_test_pred
        )

if __name__ == "__main__":
    instance = StackingModel()
    instance.f02__scalers()
    instance.f03__data_split_1()
    instance.f04_models_learning()
    instance.f05_stack()
    instance.f06__optuna_metamodel(n_trials = 10)

