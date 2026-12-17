# -*- coding: utf-8 -*-
"""
Прогноз продаж 2019 года моделями SARIMA (store sales, 2010-2019).

Пайплайн:
  1. Загрузка и разведочный анализ данных (EDA).
  2. Смена гранулярности: дни -> месяцы (среднее по каждой серии store x product).
  3. Валидация: обучение на 2010-2016, прогноз 2017-2018 (24 месяца),
     разворачивание в дни и метрики MAPE / RMSE / R2.
  4. Финальная модель: SARIMA(1,1,1)(0,1,1)[12] на 2010-2018 по каждой из 70 серий,
     прогноз 12 месяцев 2019, разворот в дневную гранулярность.
  5. Анализ остатков: Ljung-Box (после выгорания первых 13 точек), mean/std.
  6. Метрики на test.csv: MAPE, RMSE, R2.
Запуск:  python solution.py train.csv test.csv
Выход:   submission.csv, sarima_params.csv, validation_metrics.csv,
         monthly_forecast_2019.csv, plots/*.png
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("ignore")

ORDER = (1, 1, 1)
SEASONAL_ORDER = (0, 1, 1, 12)  # месячная сезонность
BURN_IN = 13  # точки выгорания (начало ряда) для анализа остатков


# ----------------------------------------------------------------------------- #
# 1. Данные                                                                      #
# ----------------------------------------------------------------------------- #
def load_data(train_path: str, test_path: str):
    train = pd.read_csv(train_path, parse_dates=["Date"])
    test = pd.read_csv(test_path, parse_dates=["Date"])
    for df in (train, test):
        df.sort_values(["store", "product", "Date"], inplace=True)
    return train, test


def eda(train: pd.DataFrame, test: pd.DataFrame) -> None:
    print("=== EDA ===")
    print(f"train: {train.shape}, {train.Date.min().date()} .. {train.Date.max().date()}")
    print(f"test:  {test.shape}, {test.Date.min().date()} .. {test.Date.max().date()}")
    print(f"пропуски: train={train.isna().sum().sum()}, test={test.isna().sum().sum()}")
    print(f"магазины: {sorted(train.store.unique())}, товары: {sorted(train.product.unique())}")
    full = pd.concat([train, test]).sort_values("Date")
    gaps = full.groupby(["store", "product"])["Date"].apply(lambda s: s.diff().dt.days.max())
    print(f"максимальный разрыв в датах внутри серии: {gaps.max()} дн. (ряды непрерывные)")


# ----------------------------------------------------------------------------- #
# 2. Гранулярность: дни -> месяцы                                                #
# ----------------------------------------------------------------------------- #
def to_monthly(train: pd.DataFrame) -> pd.DataFrame:
    g = (
        train.groupby(["store", "product", train["Date"].dt.to_period("M")])["number_sold"]
        .mean()
        .reset_index()
        .rename(columns={"Date": "month", "number_sold": "sales"})
    )
    g["month"] = g["month"].dt.to_timestamp()
    return g


def fit_sarima(values: np.ndarray, trend: str = "n") -> SARIMAX:
    model = SARIMAX(
        np.asarray(values, dtype=float),
        order=ORDER,
        seasonal_order=SEASONAL_ORDER,
        trend=trend,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return model.fit(disp=False)


def monthly_to_daily(month_pred: np.ndarray, store, product) -> pd.DataFrame:
    """Каждому дню месяца присваивается прогноз месячного среднего.
    Для почти белого шума дневных остатков это оптимальный прогноз."""
    frames = []
    months = pd.period_range("2019-01", "2019-12", freq="M")
    for month, pred in zip(months, month_pred):
        rng = pd.date_range(month.to_timestamp(), periods=month.days_in_month, freq="D")
        frames.append(pd.DataFrame({"Date": rng, "store": store, "product": product,
                                    "number_sold": pred}))
    out = pd.concat(frames, ignore_index=True)
    out["number_sold"] = out["number_sold"].round().clip(lower=0).astype(int)
    return out


# ----------------------------------------------------------------------------- #
# 3. Валидация (обучение 2010-2016 -> прогноз 2017-2018)                         #
# ----------------------------------------------------------------------------- #
def validate(monthly: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (store, product), sub in monthly.groupby(["store", "product"]):
        sub = sub.sort_values("month")
        hist = sub.loc[sub["month"] < "2017-01-01", "sales"].values
        res = fit_sarima(hist)
        fc = np.asarray(res.forecast(24))

        # фактические дневные значения 2017-2018
        d = train[(train.store == store) & (train.product == product)
                  & (train.Date >= "2017-01-01") & (train.Date < "2019-01-01")]
        months = d.Date.dt.to_period("M")
        month_map = dict(zip(pd.period_range("2017-01", "2018-12", freq="M"), fc))
        pred_daily = months.map(month_map).astype(float).values

        rows.append({"store": store, "product": product,
                     "MAPE": np.mean(np.abs((d.number_sold.values - pred_daily) / d.number_sold.values)) * 100,
                     "RMSE": np.sqrt(mean_squared_error(d.number_sold.values, pred_daily)),
                     "R2": r2_score(d.number_sold.values, pred_daily)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- #
# 4-5. Финальная модель, прогноз 2019, анализ остатков                           #
# ----------------------------------------------------------------------------- #
def final_forecast(monthly: pd.DataFrame, test: pd.DataFrame, out_dir: str = "."):
    rows, fc_frames, resid_all = [], [], []
    for (store, product), sub in monthly.groupby(["store", "product"]):
        sub = sub.sort_values("month")
        res = fit_sarima(sub["sales"].values)
        fc = np.asarray(res.forecast(12))
        resid = np.asarray(res.resid)[BURN_IN:]  # без точек выгорания
        resid_all.append(resid)
        lb = acorr_ljungbox(resid, lags=[12], return_df=True)["lb_pvalue"].iloc[0]
        prm = dict(zip(res.param_names, np.asarray(res.params)))
        rows.append({"store": store, "product": product,
                     "ar.L1": prm.get("ar.L1"), "ma.L1": prm.get("ma.L1"),
                     "ma.S.L12": prm.get("ma.S.L12"), "sigma2": prm.get("sigma2"),
                     "lb_pvalue_12": lb,
                     "resid_mean": resid.mean(), "resid_std": resid.std()})
        fc_frames.append(pd.DataFrame({"store": store, "product": product,
                                       "month": pd.period_range("2019-01", "2019-12", freq="M"),
                                       "pred": fc}))
    params = pd.DataFrame(rows)
    params.to_csv(os.path.join(out_dir, "sarima_params.csv"), index=False)

    fcdf = pd.concat(fc_frames, ignore_index=True)
    fcdf["month"] = fcdf["month"].dt.to_timestamp()
    fcdf.to_csv(os.path.join(out_dir, "monthly_forecast_2019.csv"), index=False)

    submission = pd.concat(
        [monthly_to_daily(s["pred"].values, s["store"].iloc[0], s["product"].iloc[0])
         for _, s in fcdf.groupby(["store", "product"])],
        ignore_index=True,
    )
    submission.to_csv(os.path.join(out_dir, "submission.csv"), index=False)

    # --- анализ остатков ---
    resid = np.concatenate(resid_all)
    share_white = (params["lb_pvalue_12"] > 0.05).mean() * 100
    print("\n=== Анализ остатков (после выгорания 13 точек) ===")
    print(f"Ljung-Box p > 0.05 (белый шум): {share_white:.0f}% серий")
    print(f"остатки: mean={resid.mean():.3f} (несмещённость), std={resid.std():.2f}")
    return submission, params


def score_test(test: pd.DataFrame, submission: pd.DataFrame) -> None:
    ev = test.merge(submission, on=["Date", "store", "product"], suffixes=("_act", "_pred"))
    assert len(ev) == len(test), "прогноз покрывает не все строки test.csv"
    y, yhat = ev.number_sold_act.values, ev.number_sold_pred.values
    print("\n=== Метрики на test.csv (2019, дневная гранулярность) ===")
    print(f"MAPE = {np.mean(np.abs((y - yhat) / y)) * 100:.2f}%")
    print(f"RMSE = {np.sqrt(mean_squared_error(y, yhat)):.2f}")
    print(f"R2   = {r2_score(y, yhat):.4f}")


# ----------------------------------------------------------------------------- #
def main():
    train_path = sys.argv[1] if len(sys.argv) > 1 else "train.csv"
    test_path = sys.argv[2] if len(sys.argv) > 2 else "test.csv"

    train, test = load_data(train_path, test_path)
    eda(train, test)

    monthly = to_monthly(train)
    print("\n=== Валидация (2017-2018) ===")
    val = validate(monthly, train)
    val.to_csv("validation_metrics.csv", index=False)
    print(f"MAPE (среднее) = {val.MAPE.mean():.2f}% | RMSE = {val.RMSE.mean():.2f} | R2 (среднее) = {val.R2.mean():.3f}")
    print("(R2 по отдельным низкодисперсным сериям бывает отрицательным — см. README)")

    print("\n=== Финальная модель SARIMA(1,1,1)(0,1,1)[12] на 2010-2018 ===")
    submission, params = final_forecast(monthly, test)
    score_test(test, submission)
    print("\nГотово: submission.csv")


if __name__ == "__main__":
    main()
