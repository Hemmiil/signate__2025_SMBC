from sklearn.ensemble import RandomForestRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, LSTM, Dense, Dropout, SimpleRNN
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import root_mean_squared_error
import numpy as np
import json
import lightgbm as lgb
import joblib
import pandas as pd

# チューニング対象のパラメータを取得
path = "data/00_configs/03_config.json"

with open(path, "r") as f:
    config = json.load(f)

def f01_TB_RandomForest(
        x_train, y_train, x_test=None, y_test=None, is_test=False, params={
            "n_estimators": 10
        }
        ):

    model = RandomForestRegressor(n_estimators=params["n_estimators"])
    model.fit(X=x_train, y=y_train)


    y_test_pred = model.predict(x_test)
    if is_test:
        return y_test_pred, None

    else:
        y_train_pred = model.predict(x_train)
        met = root_mean_squared_error(transform_y(y_test), transform_y(y_test_pred))
        return y_train_pred, y_test_pred, met, None

# あとでlightgbmも使えるようにする
import lightgbm as lgb
from sklearn.metrics import mean_squared_error

def f01_02_LightGBM(
        x_train, y_train, x_test=None, y_test=None, is_test=False, params={
            "n_estimators": 10
        }
    ):
    param = {
        'num_leaves': 31,
        'objective': 'regression',  # ← RMSEは回帰タスク用
        'metric': 'rmse',
        **params
    }
    num_round = param.get("n_estimators", 10)
    train_data = lgb.Dataset(x_train, label=y_train)
    model = lgb.train(param, train_data, num_round)

    y_test_pred = model.predict(x_test) if x_test is not None else None

    if is_test:
        return y_test_pred, None
    else:
        y_train_pred = model.predict(x_train)
        met = root_mean_squared_error(transform_y(y_test), transform_y(y_test_pred), ) if y_test is not None else None
        return y_train_pred, y_test_pred, met, None

def f02_TS_RNN(
        x_train, y_train, x_test=None, y_test=None, is_test=False, params={
            "neuron": 64,
            "actfunc": "tanh",
            "dropout": 0.2,
            "epochs": 300
            }
        ):
    print(x_train.shape)
    model_RNN_64 = Sequential()
    model_RNN_64.add(SimpleRNN(params["neuron"], activation=params["actfunc"]))
    model_RNN_64.add(Dropout(params["dropout"]))
    model_RNN_64.add(Dense(1, activation="linear"))

    model_RNN_64.compile(loss="mean_squared_error", optimizer="adam")
    early_stopping =  EarlyStopping(monitor='val_loss', min_delta=0.0, patience=3)

    history_RNN_64 = model_RNN_64.fit(x_train, y_train, batch_size=128, epochs=params["epochs"], validation_split=0.2, callbacks=[early_stopping])

    y_train_pred = model_RNN_64.predict(x_train)
    y_test_pred = model_RNN_64.predict(x_test)
    met = mean_absolute_error(y_test, y_test_pred)

    if is_test:
        return y_test_pred, history_RNN_64
    else:
        return y_train_pred, y_test_pred, met, history_RNN_64

def f03_TS_GRU(x_train, y_train, x_test, y_test, is_test=False, params={
    "neuron": 128,
    "actfunc": "tanh",
    "dropout": 0.2,
    "epochs": 300
}):
    model = Sequential()
    model.add(GRU(params["neuron"], activation=params["actfunc"], return_sequences=False, dropout=params["dropout"]))
    model.add(Dense(1, activation="linear"))
    model.compile(loss="mean_squared_error", optimizer="adam")
    early_stopping = EarlyStopping(monitor='val_loss', min_delta=0.0, patience=3)

    history = model.fit(
        x_train, y_train,
        batch_size=128,
        epochs=params["epochs"],
        validation_split=0.2,
        callbacks=[early_stopping]
    )

    y_train_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)
    met = mean_absolute_error(y_test, y_test_pred)

    if is_test:
        return y_test_pred, history
    else:
        return y_train_pred, y_test_pred, met, history

def f04_TS_LSTM(x_train, y_train, x_test, y_test, is_test=False, params={
    "neuron": 8,
    "actfunc": "tanh",
    "dropout": 0.2,
    "epochs": 300
}):
    model = Sequential()
    model.add(LSTM(params["neuron"], activation=params["actfunc"], dropout=params["dropout"]))
    model.add(Dense(1, activation="linear"))
    model.compile(loss="mean_squared_error", optimizer="adam")
    early_stopping = EarlyStopping(monitor='val_loss', min_delta=0.0, patience=3)

    history = model.fit(
        x_train, y_train,
        batch_size=128,
        epochs=params["epochs"],
        validation_split=0.2,
        callbacks=[early_stopping]
    )

    y_train_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)
    met = mean_absolute_error(y_test, y_test_pred)

    if is_test:
        return y_test_pred, history
    else:
        return y_train_pred, y_test_pred, met, history

def f05_timeseries_CV(x, y, trian_size):
    x_train = x[:trian_size, :]
    x_test = x[-trian_size:, :]
    y_train = y[:trian_size, :]
    y_test = y[-trian_size:, :]

    return x_train, x_test, y_train, y_test



def hpt_main(tuning_memo=None):
    import json
    import os
    import datetime

    limit = 1
    # チューニングID（ハイパーパラメータの結果群を区別するための番号）の設定
    tuning_ID = datetime.datetime.now().strftime('%m%d_%H:%M')

    # 検証用データを取得
    x_tb = np.load('data/02_01_dataset_table/x_train.npy')
    y_tb = np.load('data/02_01_dataset_table/y_train.npy')
    x_ts = np.load('data/02_02_dataset_timeseries/x_train.npy')
    y_ts = np.load('data/02_02_dataset_timeseries/y_train.npy')

    # チューニングに関するテキストを保存
    dir_path = f"data/03_tuning_metrics/{tuning_ID}"
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)
    if tuning_memo:
        with open(f"{dir_path}/tuning_memo.txt", "w") as f:
            f.write(tuning_memo)

    funcs = {
        #"01": f01_TB_RandomForest,
        "0102": f01_02_LightGBM,
        #"02": f02_TS_RNN,
        #"03": f03_TS_GRU,
        #"04": f04_TS_LSTM
    }

    metrics = {}
    for id, func in funcs.items():
        met_list = []

        dataset = {
            "01": (x_tb, y_tb,),
            "0102": (x_tb, y_tb,),
            "02": (x_ts, y_ts,),
            "03": (x_ts, y_ts,),
            "04": (x_ts, y_ts,),
        }

        for params in config["params"][f"{id}_params"][:limit]:
            x, y = dataset[id]
            x_train, x_test, y_train, y_test = f05_timeseries_CV(x, y, params["val_length"])
            _, _, met, _ = func(
                x_train, y_train, x_test, y_test, params=params
            )
            met_list.append(met)

        metrics[f"{id}_params"] = [
            {"params": params, "metrics": met} for params, met in zip(
                config["params"][f"{id}_params"], met_list
                )
            ]

        with open(f"{dir_path}/metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

def crt_submission(model_id, params, savedir):
    # とりあえず、metricsの中で最も評価指標が良かったパラメータセットを選択。選択は手動で。
    funcs = {
        #"01": f01_TB_RandomForest,
        "0102": f01_02_LightGBM,
        #"02": f02_TS_RNN,
        #"03": f03_TS_GRU,
        #"04": f04_TS_LSTM
    }
    model = funcs[model_id]

    if model_id in ("01", "0102"):
        x_train = np.load('data/02_01_dataset_table/x_train.npy')
        y_train = np.load('data/02_01_dataset_table/y_train.npy')
        x_test = np.load('data/02_01_dataset_table/x_test.npy')
        y_test = np.load('data/02_01_dataset_table/y_test.npy')
    else:
        x_train = np.load('data/02_02_dataset_timeseries/x_train.npy')
        y_train = np.load('data/02_02_dataset_timeseries/y_train.npy')
        x_test = np.load('data/02_02_dataset_timeseries/x_test.npy')
        y_test = np.load('data/02_02_dataset_timeseries/y_test.npy')

    dir_path = "data/03_02_best_model_prediction/"
    import os
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    y_pred, history = model(
        x_train, y_train, x_test, y_test, is_test=True, params=params
    )
    np.save(f"{dir_path}/y_test_pred", y_pred)

    df_sample = pd.read_csv("data/sample_submit.csv", index_col=0, header=None)

    df_sample[1] = list(transform_y(y_pred).reshape(-1))
    df_sample.to_csv(f"data/03_tuning_metrics/{savedir}/submit.csv", header=None)

    # 読み込み
def transform_y(y):
    mms_y = joblib.load('data/02_03_scaler/mms_y.pkl')
    y_pred_rescaled = mms_y.inverse_transform(y.reshape((-1,1)))
    return y_pred_rescaled

if __name__ == "__main__":
    hpt_main("tmp")