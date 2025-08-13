import numpy as np
import optuna
from sklearn.metrics import mean_squared_error
import pandas as pd
import json
import os
from prophet import Prophet
import time

DIRPATH = f'data/06_Prophet/{time.strftime("%m%d%H%M")}'
NUM_COL_IMP = 50
IMP_THRESHOLD = 1e-5
class Prophet_Optuna():
    def __init__(self):
        self.result = []
        self.pred_val, self.pred_train, self.pred_test = None, None, None

    def f01__02_get_ommit_feats(self):
        with open(
            "notes/n12/col_imp.json", "r"
        ) as f:
            col_imp = json.load(f)

        col_imp = pd.Series(col_imp).iloc[:NUM_COL_IMP].index.tolist()
        return col_imp


    def f01__get_data(self, IMP_THRESHOLD=IMP_THRESHOLD):
        df = pd.read_csv("data/train_feat5.csv")
        with open("/Users/henmi_note/signate/data/05_catboostCV/06270311/catboost_optuna.json", "r") as f:
            optuna_result = json.load(f)

        id = np.argmin(
            [adict["val_rmse_1.0"] for adict in optuna_result]
        )

        features = optuna_result[id]
        self.features_selected = [col for col, importance in features["feats_importance"][1].items() if (importance > IMP_THRESHOLD) and "f09" not in col]

        # 訓練データとテストデータの不均衡の原因特徴量を除去
        self.features_ommit = self.f01__02_get_ommit_feats()
        self.features_selected = [
            col for col in self.features_selected if col not in self.features_ommit
        ]

        self.df = df.rename({
            "time": "ds",
            "price_actual": "y"
        }, axis="columns")
        self.test_size = 8760
        self.df_test = self.df.iloc[-self.test_size:].copy()
        print(len(self.df.columns))

    def f01__01_crt_dataset(self, val_size):
        # 評価データの行数が8760だと過学習してるっぽい。そのため評価データ範囲を1.2倍にする
        self.df_train = self.df.iloc[:-(val_size + self.test_size)].copy()
        self.df_val = self.df.iloc[-(val_size + self.test_size):-self.test_size].copy()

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


    def f02__objective_variable(self):

        def objective(trial):
            params = {
                'changepoint_range': trial.suggest_discrete_uniform('changepoint_range', 0.8, 0.95, 0.001),
                'n_changepoints': trial.suggest_int('n_changepoints', 20, 40),
                'changepoint_prior_scale': trial.suggest_discrete_uniform('changepoint_prior_scale', 0.001, 0.5, 0.001),
                'seasonality_prior_scale': trial.suggest_discrete_uniform('seasonality_prior_scale', 1, 25, 0.5),
                'yearly_fourier': trial.suggest_int('yearly_fourier', 5, 15),
                'monthly_fourier': trial.suggest_int('monthly_fourier', 3, 12),
                'weekly_fourier': trial.suggest_int('weekly_fourier', 3, 7),
                'quaterly_fourier': trial.suggest_int('quaterly_fourier', 3, 10),
                'yearly_prior': trial.suggest_discrete_uniform('yearly_prior', 1, 25, 0.5),
                'monthly_prior': trial.suggest_discrete_uniform('monthly_prior', 1, 25, 0.5),
                'weekly_prior': trial.suggest_discrete_uniform('weekly_prior', 1, 25, 0.5),
                'quaterly_prior': trial.suggest_discrete_uniform('quaterly_prior', 1, 25, 0.5)
            }

            train_rmse = []
            val_rmse = []
            for val_size in [8760]:
                self.f01__01_crt_dataset(val_size)

                df_train, df_val = self.df_train.copy(), self.df_val.copy()
                cap = int(np.percentile(df_train["y"], 95))
                floor = int(np.percentile(df_train["y"], 5))

                m = Prophet(
                    changepoint_range=params['changepoint_range'],
                    n_changepoints=params['n_changepoints'],
                    changepoint_prior_scale=params['changepoint_prior_scale'],
                    seasonality_prior_scale=params['seasonality_prior_scale'],
                    yearly_seasonality=False,
                    weekly_seasonality=False,
                    daily_seasonality=False,
                    growth='logistic',
                    seasonality_mode='additive'
                )

                m.add_seasonality('yearly', period=365.25, fourier_order=params['yearly_fourier'], prior_scale=params['yearly_prior'])
                m.add_seasonality('monthly', period=30.5, fourier_order=params['monthly_fourier'], prior_scale=params['monthly_prior'])
                m.add_seasonality('weekly', period=7, fourier_order=params['weekly_fourier'], prior_scale=params['weekly_prior'])
                m.add_seasonality('quaterly', period=365.25 / 4, fourier_order=params['quaterly_fourier'], prior_scale=params['quaterly_prior'])

                df_train['cap'] = cap
                df_train['floor'] = floor
                df_val['cap'] = cap
                df_val['floor'] = floor

                for col in self.features_selected:
                    m.add_regressor(col)

                m.fit(df_train)

                future = df_val[["ds", "cap", "floor"]].copy()
                for col in self.features_selected:
                    future[col] = df_val[col]

                train_pred = m.predict(df_train)
                val_pred = m.predict(future)

                train_rmse.append(np.sqrt(mean_squared_error(train_pred["yhat"], df_train["y"])))
                val_rmse.append(np.sqrt(mean_squared_error(val_pred["yhat"], df_val["y"])))

            self.result.append({
                "params": params,
                "train_rmse": train_rmse,
                "val_rmse": val_rmse
            })

            if not os.path.exists(DIRPATH):
                os.makedirs(DIRPATH)
            with open(f"{DIRPATH}/optuna.json", "w") as f:
                json.dump(self.result, f, indent=2)

            return val_rmse[1]

        return objective

    def f03__optuna_parameter(self, n_trials):
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=42))
        study.optimize(self.f02__objective_variable(), n_trials=n_trials)
        self.study = study
        self.optuna_best_params = study.best_params

    def f04__train_and_predict(self, best_params=None):
        if best_params is None:
            best_params = self.optuna_best_params
        features_selected = self.features_selected

        self.f01__01_crt_dataset(val_size=0)
        df_train = self.df_train.copy()
        df_test = self.df_test.copy()
        cap = int(np.percentile(df_train["y"], 95))
        floor = int(np.percentile(df_train["y"], 5))

        m = Prophet(
            changepoint_range=best_params['changepoint_range'],
            n_changepoints=best_params['n_changepoints'],
            changepoint_prior_scale=best_params['changepoint_prior_scale'],
            seasonality_prior_scale=best_params['seasonality_prior_scale'],
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            growth='logistic',
            seasonality_mode='additive'
        )

        m.add_seasonality('yearly', period=365.25, fourier_order=best_params['yearly_fourier'], prior_scale=best_params['yearly_prior'])
        m.add_seasonality('monthly', period=30.5, fourier_order=best_params['monthly_fourier'], prior_scale=best_params['monthly_prior'])
        m.add_seasonality('weekly', period=7, fourier_order=best_params['weekly_fourier'], prior_scale=best_params['weekly_prior'])
        m.add_seasonality('quaterly', period=365.25 / 4, fourier_order=best_params['quaterly_fourier'], prior_scale=best_params['quaterly_prior'])

        for df_ in [df_train, df_test]:
            df_["cap"] = cap
            df_["floor"] = floor

        for col in features_selected:
            m.add_regressor(col)

        m.fit(df_train)

        self.m = m
        self.pred_cv = m.predict(df_train)
        self.pred_test = m.predict(df_test)

    def f04__train_and_predict2(self, best_params=None):
        # 2016年以降のデータから学習
        if best_params is None:
            best_params = {
                "changepoint_range": 0.925,
                "n_changepoints": 24,
                "changepoint_prior_scale": 0.091,
                "seasonality_prior_scale": 5.0,
                "yearly_fourier": 8,
                "monthly_fourier": 8,
                "weekly_fourier": 5,
                "quaterly_fourier": 5,
                "yearly_prior": 15.5,
                "monthly_prior": 4.0,
                "weekly_prior": 8.0,
                "quaterly_prior": 9.5
                }

        features_selected = self.features_selected

        self.f01__01_crt_dataset(val_size=0)
        df_train = self.df_train.iloc[8760:].copy()
        df_test = self.df_test.copy()
        # cap = int(np.percentile(df_train["y"], 95))
        # floor = int(np.percentile(df_train["y"], 5))
        cap = df_train["y"].max()
        floor = df_train["y"].min()

        m = Prophet(
            changepoint_range=best_params['changepoint_range'],
            n_changepoints=best_params['n_changepoints'],
            changepoint_prior_scale=best_params['changepoint_prior_scale'],
            seasonality_prior_scale=best_params['seasonality_prior_scale'],
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            growth='logistic',
            seasonality_mode='additive'
        )

        m.add_seasonality('yearly', period=365.25, fourier_order=best_params['yearly_fourier'], prior_scale=best_params['yearly_prior'])
        m.add_seasonality('monthly', period=30.5, fourier_order=best_params['monthly_fourier'], prior_scale=best_params['monthly_prior'])
        m.add_seasonality('weekly', period=7, fourier_order=best_params['weekly_fourier'], prior_scale=best_params['weekly_prior'])
        m.add_seasonality('quaterly', period=365.25 / 4, fourier_order=best_params['quaterly_fourier'], prior_scale=best_params['quaterly_prior'])

        for df_ in [df_train, df_test]:
            df_["cap"] = cap
            df_["floor"] = floor

        for col in features_selected:
            m.add_regressor(col)

        m.fit(df_train)

        self.m = m
        self.pred_cv = m.predict(df_train)
        self.pred_test = m.predict(df_test)

    def f05__store_result(self):
        if not os.path.exists(DIRPATH):
            os.makedirs(DIRPATH)

        np.save(f"{DIRPATH}/y_pred_test_rescaled.npy", self.pred_test["yhat"].values)

        np.save(f"{DIRPATH}/y_pred_cv_rescaled.npy", self.pred_cv["yhat"].values)


if __name__ == "__main__":
    instance = Prophet_Optuna()
    instance.f01__get_data()
    instance.f03__optuna_parameter(n_trials=10)  # 軽くテストする場合は1試行
    instance.f04__train_and_predict()
    instance.f05__store_result()
