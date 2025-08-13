import json
import pandas as pd
import datetime
from sklearn.impute import SimpleImputer, KNNImputer
import numpy as np
from holidays import country_holidays


with open("data/00_configs/configs.json", "r") as f:
    configs = json.load(f)


def f01__inputation(df):
    imp = KNNImputer()

    df_numeric = df[df.columns[np.logical_or(
        df.dtypes=="int",
        df.dtypes=="float"
    )]]

    df_numeric_inp = imp.fit_transform(df_numeric)
    df[df.columns[np.logical_or(
        df.dtypes=="int",
        df.dtypes=="float"
    )]] = df_numeric_inp

    return df

def f01_inputation2(df):
    df_cp = df.copy()
    df_cp = df.interpolate()
    return df_cp

# タイムスタンプに相当するカラムをdatetime型に変換
# 変換対象のカラムはconfigs で指定
def f01_01_rm_except(df):

    df = df.set_index(configs["datetime_col"])
    same_time = configs["same_time_diff_tz"]
    df = df.drop(
        [f"{v}+02:00" for v in same_time], axis="index"
    )
    df = df.reset_index()

    return df

def f02__datetime_convert(df):
    col = configs["datetime_col"]
    df[col] = df[col].apply(
        lambda x: datetime.datetime.strptime(x[:-6], configs["datetime_type"])
    )
    return df

def f03__delete_constant_columns(df):
    constant_columns = [col for col in df.columns if df[col].nunique() == 1]
    df = df.drop(columns=constant_columns)
    return df

def f04__clipping(df):
    pressure_columns = [col for col in df.columns if 'pressure' in col]
    df[pressure_columns] = df[pressure_columns].clip(upper=1090)
    wind_speed_columns = [col for col in df.columns if 'wind_speed' in col]
    df[wind_speed_columns] = df[wind_speed_columns].clip(upper=18)
    return df

def f05__discomfort_index(df):
    with open("data/Cities.json", "r") as f:
        cities = json.load(f)
    for city in cities:
        temp = df[f"{city}_temp"]
        humidity = df[f"{city}_humidity"]
        df[f"f05__{city}_discomfort_index"] = temp * 0.81 + (humidity / 100) * (temp - 14.3) + 46.3

        df[f"f05__{city}_discomfort_index_diff_abs"] = (df[f"f05__{city}_discomfort_index"] - 65).abs()

    temp_columns = [col for col in df.columns if 'temp' in col]
    df = df.drop(columns=temp_columns)
    humidity_columns = [col for col in df.columns if 'humidity' in col]
    df = df.drop(columns=humidity_columns)

    return df

def f06__sum_generations(df):
    generation_columns = [col for col in df.columns if 'generation' in col]
    df['f06__generation_sum'] = df[generation_columns].sum(axis=1)

    hydro_generations_columns = [col for col in df.columns if 'hydro' in col]
    df['f06__hydro_sum'] = df[hydro_generations_columns].sum(axis=1)

    fossil_generations_columns = [col for col in df.columns if 'fossil' in col]
    df['f06__fossil_sum'] = df[fossil_generations_columns].sum(axis=1)

    return df

# datetimeに関する特徴量エンジニアリング
def f07__features_engineering_time(df):
    col = configs["datetime_col"]
    df["f07__datetime"] = pd.to_datetime(df[col])
    df2 = df.copy()
    df2["f07__month"] = df2[col].apply(lambda x: x.month)
    df2["f07__week"] = df2[col].apply(lambda x: x.week)
    df2["f07__weekday"] = df2[col].apply(lambda x: x.weekday())
    df2["f07__weekofyear"] = df2[col].apply(lambda x: x.weekofyear)
    df2["f07__day"] = df2[col].apply(lambda x: x.day)
    # df2["f07__year"] = df2[col].apply(lambda x: x.year)
    df2["f07__hour"] = df2[col].apply(lambda x: x.hour)
    df2["f07__date_from_start"] = np.arange(len(df))

    return df2

def f08__features_engineering_time_hensoku(df):
    # 土日フラグ
    ## 土曜日は５、日曜日は６
    df2 = df.copy()
    df2["f08__day_SatSun"] = df2["f07__day"].apply(
        lambda x: True if x ==5 or x == 6 else False
        )
    return df2

def f09_features_engineering_time_circler(df):
    df2 = df.copy()

    for col in ["f07__month", "f07__week", "f07__weekday", "f07__weekofyear", "f07__hour", "f07__day"]:
        period = df2[col].max()
        df2[f"f09__{col}_sin"] = df2[col].astype("float").apply(lambda x: np.sin(2 * np.pi * x / period))
        df2[f"f09__{col}_cos"] = df2[col].astype("float").apply(lambda x: np.cos(2 * np.pi * x / period))
        df2 = df2.drop(col, axis="columns")
    return df2

# ラグ特徴量を出力
def f10_add_lag(df):
    get_lag = configs["get_lag"]
    df_lag = df.copy()
    for col, lags in get_lag.items():
        for lag in lags:
            df_lag[f'f10__{col}_lag_{lag}'] = df_lag[col].shift(lag)
    return df_lag

# 差分特徴量を出力
def f16_add_diff(df):
    get_lag = configs["get_lag"]
    df_diff = df.copy()
    for col, lags in get_lag.items():
        for lag in lags:
            df_diff[f'f16__{col}_diff_{lag}'] = df_diff[col] - df_diff[col].shift(lag)
    return df_diff

# 移動平均を出力
def f11_add_movingaverage(df):
    get_ma = configs["get_ma"]
    df_ma = df.copy()
    for col, windows in get_ma.items():
        for window in windows:
            df_ma[f'f11__{col}_ma_{window}'] = df_ma[col].rolling(window=window).mean()
    return df_ma

def f12_categorical_data(df):
    df_cat = df.copy()
    with open("data/Cities.json", "r") as f:
        cities = json.load(f)

    subcols = [
        "main", "description", "icon", "id"
    ]

    cols = [f"{city}_weather_{subcol}" for city in cities for subcol in subcols ]
    df_cat_ = pd.get_dummies(df_cat[cols].astype("category"), drop_first=True).astype(int)
    df_cat[cols]

    df_cat = df_cat.drop(cols, axis="columns")
    df_cat = pd.concat([df_cat, df_cat_], axis="columns")
    return df_cat

def f13_holiday(df):

    any_holidays = country_holidays('ES', language="en_US")

    df_cp = df.copy()
    df_cp["holiday"] = df_cp["time"].apply(lambda x: any_holidays.get(x))
    df_cp["holiday"] = df_cp["holiday"].fillna("tmp")

    # 前後24h にフラグ作成
    df_holidays = pd.get_dummies(
        df_cp["holiday"], drop_first=False, prefix="f13__"
    ).astype("int").rolling(24, center=True).mean().fillna(0)

    df_cp = df_cp.drop("holiday", axis="columns")
    df_cp = pd.concat([df_cp, df_holidays], axis="columns")
    return df_cp.reset_index(drop=True)

def f14_wind(df):
    with open("data/Cities.json", "r") as f:
        cities = json.load(f)

    wind_degs = [f"{city}_wind_deg" for city in cities]
    wind_speeds = [f"{city}_wind_speed" for city in cities]

    df_cp = df.copy()

    for i, city in enumerate(cities):
        t = df_cp[wind_degs[i]]
        r = df_cp[wind_speeds[i]]

        x = r * np.cos( 2 * np.pi * t / 360 )
        y = r * np.sin( 2 * np.pi * t / 360 )
        df_cp[f"f14__{city}_wind_longitude"] = x
        df_cp[f"f14__{city}_wind_latitude"] = y
        df_cp = df_cp.drop([f"{city}_wind_deg", f"{city}_wind_speed"], axis="columns")
    return df_cp

def f15_square(df):
    with open("data/00_configs/configs.json", "r") as f:
        configs = json.load(f)
    cols_get_square = configs["get_square"]
    for col in cols_get_square:
        df[f"f15__{col}__square"] = df[col]**2
    return df

def f17__target_ma(df):
    get_ma = {
        "price_actual": [48]
    }
    df_ma = df.copy()
    for col, windows in get_ma.items():
        for window in windows:
            df_ma[col] = df_ma[col].rolling(window=window).mean()
    return df_ma


def main():
    # データ取得
    df = pd.read_csv(configs["train_path"], index_col=0).reset_index(drop=True)
    fancs = [
        f01__inputation,
        f02__datetime_convert,
        f03__delete_constant_columns,
        f04__clipping,
        f05__discomfort_index,
        f06__sum_generations,
        f07__features_engineering_time,
        f08__features_engineering_time_hensoku,
        f09_features_engineering_time_circler,
        f12_categorical_data,
        f13_holiday,
        f14_wind,
        f10_add_lag,
        f11_add_movingaverage,
        f16_add_diff,
        f17__target_ma,
    ]
    for i, fanc in enumerate(fancs):
        df = fanc(df)
        df.to_csv(f"data/x_{i}.csv")
        print(f"step {i} done")

    df.dropna().to_csv("data/train_feat7.csv", index=0)


if __name__ == "__main__":
    main()