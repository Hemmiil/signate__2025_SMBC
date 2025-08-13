from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler
import pandas as pd
import numpy as np
import json
import os
import joblib
from tqdm import tqdm


class F():
    def __init__(self):
        with open("data/00_configs/configs.json", "r") as f:
            self.configs = json.load(f)

        self.df = pd.read_csv(
            self.configs["data_After_Features_Engineering_path"]
            )
        self.feature = self.df[self.f00_get_selected_feats2()]
        self.target = self.df[self.configs["feature_target"]]

        # target のスケーリング

        self.train_x, self.train_y, self.test_x, self.test_y = None,None,None,None

        self.train_x_timestep, self.train_y_timestep, self.test_x_timestep, self.test_y_timestep = None,None,None,None

        self.scaler_x = RobustScaler()
        self.scaler_y = RobustScaler()
        # self.scaler_x = StandardScaler()
        # self.scaler_y = StandardScaler()

        self.y1_scaled_cv = None
        self.X_scaled_cv = None

        # 次にやること：特徴量をめっちゃ限定する
        # self.selected_features = self.f00_get_selected_feats()
        self.selected_features = self.f00_get_selected_feats2()

    def f00_get_selected_feats(self):
        import json

        m_val = np.load("data/05_LassoCV/m_val.npy")
        with open("data/05_LassoCV/feats_selected.json", "r") as f:
            feats_selected_store = json.load(f)
        best_alpha_id = np.argmin(np.mean(m_val, axis=1))

        features_list = [set(fs) for fs in feats_selected_store[best_alpha_id]]

        features_set_list = [set(fs) for fs in features_list]
        features_selected = set()
        for fs in features_set_list:
            features_selected = features_selected or fs

        return np.sort(list(features_selected)).tolist()

    def f00_get_selected_feats2(self):
        import json

        with open("notes/FeaturesAll.json", "r") as f:
            feats_selected = json.load(f)
        return feats_selected


    def f01_train_test_split(self):
        # train, val, test 分割
        feature, target = self.feature[self.selected_features].select_dtypes("float"), self.target
        print(feature, target)
        test_size = self.configs["test_size"]
        train_size = len(feature) - test_size
        train_x = feature.iloc[:train_size, :]
        test_x = feature.iloc[train_size:, :].reset_index(drop=True)
        train_y = target.iloc[:train_size]
        test_y = target.iloc[train_size:].reset_index(drop=True)
        self.train_x, self.train_y, self.test_x, self.test_y = train_x, train_y, test_x, test_y

    def f02__scalers(self):
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()

        self.train_x_scaled = pd.DataFrame(
            self.scaler_x.fit_transform(self.train_x), columns=self.train_x.columns
        )

        self.test_x_scaled = pd.DataFrame(
            self.scaler_x.transform(self.test_x), columns=self.test_x.columns
        )

        self.train_y_scaled = self.scaler_y.fit_transform(self.train_y)

        self.test_y_scaled = self.test_y

    def f03_timestep_split(self, timesteps, early_stop=1e8):
        # タイムステップ分割
        # timesteps = self.configs["timesteps"]

        train_x, train_y, test_x, test_y  = self.train_x_scaled, self.train_y_scaled, self.test_x_scaled, self.test_y_scaled

        # -----------
        train_x_arr = train_x.values  # pandas → numpy
        n_total = min(train_x_arr.shape[0], int(early_stop))
        n_samples = n_total - timesteps
        n_features = train_x_arr.shape[1]

        # 空配列を事前確保（必要に応じて np.memmap に変更）
        data_x = np.empty((n_samples, timesteps, n_features), dtype=np.float32)

        for i in tqdm(range(n_samples), desc="Generating Train"):
            data_x[i] = train_x_arr[i:i+timesteps, :]

        train_x_timestep = np.array(data_x)

        ##  timesteps 件目以降のデータを目的変数に
        train_y_timestep = train_y[timesteps:min(train_x.shape[0], early_stop)]
        # -----------

        # -----------
        test_x_arr = test_x.values  # pandas → numpy
        n_total = min(test_x_arr.shape[0], int(early_stop))
        n_samples = n_total - timesteps
        n_features = test_x_arr.shape[1]

        # 空配列を事前確保（必要に応じて np.memmap に変更）
        data_x = np.empty((n_samples, timesteps, n_features), dtype=np.float32)

        for i in tqdm(range(n_samples), desc="Generating Train"):
            data_x[i] = test_x_arr[i:i+timesteps, :]

        test_x_timestep = np.array(data_x)

        ##  timesteps 件目以降のデータを目的変数に
        train_y_timestep = train_y[timesteps:min(train_x.shape[0], early_stop)]
        # -----------

        ## timesteps 件目以降のデータを目的変数に
        test_y_timestep = test_y[timesteps:min(train_x.shape[0], early_stop)]

        self.train_x_timestep, self.train_y_timestep, self.test_x_timestep, self.test_y_timestep = train_x_timestep, train_y_timestep, test_x_timestep, test_y_timestep

    def main(self):
        self.f01_train_test_split()
        self.f02__scalers()
        # self.f03_timestep_split()

if __name__ == "__main__":
    f = F()
    f.main()

    # タイムステップで区切ったデータ。時系列データ専用モデル向け
    for timestep in [24*7]:
        f.f03_timestep_split(timesteps=timestep)
        x_train_timestep, y_train_timestep, x_test_timestep, y_test_timestep = f.train_x_timestep, f.train_y_timestep, f.test_x_timestep, f.test_y_timestep

        dir_path = f'data/02_02_dataset_timeseries/StScale/timestep_{timestep}'
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
        np.save(f'{dir_path}/x_train', x_train_timestep)
        np.save(f'{dir_path}/y_train', y_train_timestep)
        np.save(f'{dir_path}/x_test', x_test_timestep)
        np.save(f'{dir_path}/y_test', y_test_timestep)
        print(f"-----------timestep {timestep} done""-----------)")