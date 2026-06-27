import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
import itertools
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
import statsmodels.tsa.api as smt
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
import lightgbm as lgb
from sklearn.metrics import classification_report
from sklearn.metrics import mean_absolute_error, mean_squared_error
pd.set_option('display.max_columns', 500)
pd.set_option('display.max_rows', 500)
import warnings
warnings.filterwarnings('ignore')
plt.style.use("seaborn-v0_8")
df = pd.read_csv(r"C:\Users\Firat\Downloads\turkiye_peak_demand_2019_2024_simulated.csv")
df.head()
df.shape
df.info()

# Datetime i Pandas'in anlayabilecegi formata çeviriyoruz
df["datetime_trt"] = pd.to_datetime(df["datetime_trt"])
df = df.sort_values("datetime_trt")
df.set_index("datetime_trt", inplace = True)

df.describe().T

# Null (ve ya NaN) değerlerimizin olup olmadığını kontrol ediyoruz
df.isnull().sum()
#Yokmuş, çok iyi arkadaşlar

#EDA (EXPLORATORY DATA ANALYSIS)
#Demand-in ümumi davranışı (time series)

plt.figure(figsize = (14,5))
df["demand_mw_simulated"].plot()
plt.title("Hourly Electricity Demand (2019–2024)")
plt.ylabel("MW")
plt.show()

# Yıllık trend
df_year = df.resample("Y")["demand_mw_simulated"].mean()

df_year.plot(figsize = (10,4), marker = "o")
plt.title("Average Yearly Electricity Demand")
plt.ylabel("MW")
plt.show()

# Saatlık peak analizi
df["hour"] = df.index.hour

hourly_avg = df.groupby("hour")["demand_mw_simulated"].mean()

hourly_avg.plot(kind = "bar", figsize = (10,4))
plt.title("Average Demand by Hour")
plt.ylabel("MW")
plt.show()

# Weekend vs Weekday
sns.boxplot(
    x = "is_weekend",
    y = "demand_mw_simulated",
    data = df.reset_index())
plt.title("Weekend vs Weekday Demand")
plt.show()

# Aylık mevsimsellik (Seasonality)
monthly_avg = df.groupby("month")["demand_mw_simulated"].mean()

monthly_avg.plot(kind="line", marker="o")
plt.title("Average Demand by Month")
plt.show()

threshold = df["demand_mw_simulated"].quantile(0.99)
df[df["demand_mw_simulated"] > threshold]
# Arkadaşlar, bunlar pik noktalardir, dikkat etseniz hafta içi peakler çok var, ama hafta sonları olmuyor


#Feature Engineering
df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)


df["lag_1h"] = df["demand_mw_simulated"].shift(1) #1 saat önceki demand
df["lag_24h"] = df["demand_mw_simulated"].shift(24) #1 gun önceki demand
df["lag_168h"] = df["demand_mw_simulated"].shift(168) #1 hafta önceki demand

df["rolling_24h_mean"] = df["demand_mw_simulated"].rolling(24).mean() #son 1 gunun orta değeri
df["rolling_168h_mean"] = df["demand_mw_simulated"].rolling(168).mean() # son 1 haftanin orta değeri

# Arkadaşlar, şimdi bakalım en yüksek elektrik talebi nerdeymiş
threshold = df["demand_mw_simulated"].quantile(0.90)
df["is_peak"] = (df["demand_mw_simulated"] >= threshold).astype(int)
df['is_peak']

# Arkadaşlar, şimdi NaN (Null) değerlerimizi veriden düşüyoruz, modelleme işlerinizi kolaylaştırmak için
df_model = df.dropna()


#Bağımlı değişkenin logaritmasını alalım

df_model["demand_mw_simulated"]=np.log1p(df_model["demand_mw_simulated"].values)

df_model.head()

#hata değerlendirme ölçütlerimizi fonksiyonlaştıralım
def smape(preds,target):
    n=len(preds)
    masked_arr = ~((preds==0) & (target==0))
    preds,target=preds[masked_arr],target[masked_arr]
    num=np.abs(preds-target)
    denom=np.abs(preds)+np.abs(target)
    smape_val=(100*np.mean(num/denom))
    return smape_val

def lgbm_smape(preds,train_data):
    labels=train_data.get_label()
    smape_val=smape(np.expm1(preds),np.expm1(labels))
    return "SMAPE",smape_val,False


#train ve test seti olarak bölelim df'i

train=df_model[:"2023-12-31 23:59:59"]
len(train)
test=df_model["2024-01-01 00:00:00":]
len(test)

y_train=train["demand_mw_simulated"]
X_train=train.drop("demand_mw_simulated", axis=1)

y_test=test["demand_mw_simulated"]
X_test=test.drop("demand_mw_simulated", axis=1)

len(X_train)
len(X_test)
len(y_train)
len(y_test)


#Hyperparameter optimizasyonu ve Model kurulumu kısmına geçelim

#split fonksiyonumuzu yazalım

def walk_forward_splits(df,n_splits=3):
    split_size=len(df)//(n_splits+1)
    splits=[]

    for i in range(n_splits):
        train_end=split_size * (i+1)
        val_end=split_size * (i+2)

        train=df.iloc[:train_end]
        val=df.iloc[train_end:val_end]

        splits.append([train,val])
    return splits

#param_gridleri ayarlayalım

param_grid={
    "learning_rate": [0.03, 0.05, 0.1],
    "num_leaves": [31, 63],
    "min_data_in_leaf": [20, 50, 100],
    "feature_fraction": [0.7, 0.8, 0.9],
    "bagging_fraction": [0.7, 0.8, 0.9],
}

#Manual grid_search
best_score = np.inf
best_params = None

splits = walk_forward_splits(df_model, n_splits=3)

for params_candidate in itertools.product(
    param_grid["learning_rate"],
    param_grid["num_leaves"],
    param_grid["min_data_in_leaf"],
    param_grid["feature_fraction"],
    param_grid["bagging_fraction"],
):

    params = {
        "objective": "regression",
        "metric": "None",
        "learning_rate": params_candidate[0],
        "num_leaves": params_candidate[1],
        "min_data_in_leaf": params_candidate[2],
        "feature_fraction": params_candidate[3],
        "bagging_fraction": params_candidate[4],
        "bagging_freq": 5,
        "seed": 42,
        "verbose": -1
    }

    fold_scores = []

    for train, val in splits:
        X_train = train.drop("demand_mw_simulated", axis=1)
        y_train = train["demand_mw_simulated"]

        X_val = val.drop("demand_mw_simulated", axis=1)
        y_val = val["demand_mw_simulated"]

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val)

        model = lgb.train(
            params,
            train_data,
            valid_sets=[val_data],
            feval=lgbm_smape,
            num_boost_round=500,
        )

        preds = np.expm1(model.predict(X_val))
        true = np.expm1(y_val.values)

        fold_scores.append(smape(preds, true))

    avg_score = np.mean(fold_scores)

    if avg_score < best_score:
        best_score = avg_score
        best_params = params

#Modeli kuralım
model = lgb.train(
    best_params,
    lgb.Dataset(X_train, label=y_train),
    valid_sets=[lgb.Dataset(X_test, label=y_test)],
    feval=lgbm_smape,
    num_boost_round=500,
)

# Test seti üzerinde tahmin
pred_log = model.predict(X_test)
pred = np.expm1(pred_log)  # log'dan geri dönüştür

# Gerçek değerler
y_true = np.expm1(y_test.values)  # log'dan geri dönüştür

# Tahminler
y_pred = pred

# SMAPE
smape_val = smape(y_pred, y_true)

# MAE
mae_val = mean_absolute_error(y_true, y_pred)

# RMSE
rmse_val = np.sqrt(mean_squared_error(y_true, y_pred))

print(f"SMAPE: {smape_val:.2f}%")
print(f"MAE: {mae_val:.2f} MW")
print(f"RMSE: {rmse_val:.2f} MW")


def plot_train_test_predictions(train, test, y_pred, title):
    mae_val = mean_absolute_error(np.expm1(test["demand_mw_simulated"].values), y_pred)

    plt.figure(figsize=(14, 6))
    # Train verisi
    plt.plot(train.index, np.expm1(train["demand_mw_simulated"]), label="Train", color="blue")
    # Test gerçek verisi
    plt.plot(test.index, np.expm1(test["demand_mw_simulated"]), label="Test (Gerçek)", color="green")
    # Test tahminleri
    plt.plot(test.index, y_pred, label="Tahmin", color="red", alpha=0.7)

    plt.title(f"{title} - Test MAE: {round(mae_val, 2)} MW")
    plt.xlabel("Tarih")
    plt.ylabel("Elektrik Talebi (MW)")
    plt.legend()
    plt.show()


plot_train_test_predictions(train, test, pred, "Elektrik Talebi Tahminleri")


def plot_lgb_importance(model, plot=False, num=10):
    gain = model.feature_importance(importance_type='gain')
    split = model.feature_importance(importance_type='split')
    feat_names = model.feature_name()

    feat_imp = pd.DataFrame({
        "feature": feat_names,
        "split": split,
        "gain": 100 * gain / gain.sum()
    }).sort_values(by="gain", ascending=False)

    if plot:
        plt.figure(figsize=(10, 8))
        sns.set(font_scale=1)
        sns.barplot(x="gain", y="feature", data=feat_imp.head(num))
        plt.title("Top Feature Importance (Gain)")
        plt.tight_layout()
        plt.show()
    else:
        print(feat_imp.head(num))


plot_lgb_importance(model, plot=True, num=10)

#Peak değerleri yakalayalım şimdi
def predict_peaks(model, X, threshold=None):
    pred_log = model.predict(X)
    pred_mw = np.expm1(pred_log)

    if threshold is None:
        threshold = np.percentile(pred_mw, 90)

    peaks_pred = (pred_mw >= threshold).astype(int)

    return peaks_pred, pred_mw


peaks_pred, pred_mw = predict_peaks(model, X_test)
print(classification_report(test["is_peak"], peaks_pred))

#overfit var mı kontrol edelim
def overfit_metrics(train, test, model):


    # Train tahminleri
    X_train = train.drop("demand_mw_simulated", axis=1)
    y_train_true = np.expm1(train["demand_mw_simulated"].values)
    y_train_pred = np.expm1(model.predict(X_train))

    # Test tahminleri
    X_test = test.drop("demand_mw_simulated", axis=1)
    y_test_true = np.expm1(test["demand_mw_simulated"].values)
    y_test_pred = np.expm1(model.predict(X_test))

    # Train metrikleri
    train_mae = mean_absolute_error(y_train_true, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train_true, y_train_pred))
    train_smape = smape(y_train_pred, y_train_true)

    # Test metrikleri
    test_mae = mean_absolute_error(y_test_true, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test_true, y_test_pred))
    test_smape = smape(y_test_pred, y_test_true)

    # Farkları hesapla
    diff_mae = test_mae - train_mae
    diff_rmse = test_rmse - train_rmse
    diff_smape = test_smape - train_smape

    # Rapor
    report = pd.DataFrame({
        "MAE": [train_mae, test_mae, diff_mae],
        "RMSE": [train_rmse, test_rmse, diff_rmse],
        "SMAPE": [train_smape, test_smape, diff_smape]
    }, index=["Train", "Test", "Test-Train"])

    return report

overfit_report = overfit_metrics(train, test, model)
print(overfit_report)


def plot_peaks(train, test, y_pred, peak_col="is_peak"):
    y_true = np.expm1(test["demand_mw_simulated"].values)
    plt.figure(figsize=(15,6))
    # Test gerçek
    plt.plot(test.index, y_true, label="Gerçek Demand", color="green")
    # Test tahmin
    plt.plot(test.index, y_pred, label="Tahmin Demand", color="red", alpha=0.7)
    # Gerçek peakler
    real_peaks = test[peak_col] == 1
    plt.scatter(
        test.index[real_peaks],
        y_true[real_peaks],
        color="blue",
        label="Gerçek Peak",
        s=25
    )
    # Tahmin peakler
    pred_peaks = peaks_pred == 1
    plt.scatter(
        test.index[pred_peaks],
        y_pred[pred_peaks],
        color="black",
        marker="x",
        label="Tahmin Peak",
        s=40
    )
    plt.title("Peak Demand: Gerçek vs Tahmin")
    plt.ylabel("MW")
    plt.xlabel("Tarih")
    plt.legend()
    plt.show()

plot_peaks(train, test, pred)

#df e peak tahminlerimizi ve tüketim tahminlerimizi ekleyelim
test = test.copy()

test["is_guessed_peak"] = peaks_pred
test["predicted_demand_mw"] = pred_mw
#log olarak kalan sütun var onu düzeltelim
test["demand_mw_simulated"] = np.expm1(test["demand_mw_simulated"])

#son df i dışarı aktaralım
test.to_csv("lightGBM_final_version",index=True)


test.head()














