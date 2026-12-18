"""Hourly bike-rental demand forecasting with leakage-safe chronological evaluation.

Expected input: data/hour.csv from UCI Bike Sharing Dataset (ID 275).
Target: cnt at hour t, using only information available through hour t-1
plus calendar information known in advance for hour t.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

os.environ.setdefault(
    "KERAS_HOME", str(Path(__file__).resolve().parent / "outputs" / ".keras")
)

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError as exc:
    raise ImportError("Thiếu xgboost. Hãy cài bằng: pip install xgboost") from exc

try:
    import tensorflow as tf
    from tensorflow.keras import Model
    from tensorflow.keras.layers import Input, LSTM, GRU, Dense, Concatenate, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
except ImportError as exc:
    raise ImportError("Thiếu TensorFlow. Hãy cài bằng: pip install tensorflow") from exc


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "hour.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR = OUTPUT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
WINDOW = 24  # 24 giờ gần nhất dùng để dự báo giờ kế tiếp


def make_calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Các biến lịch của chính giờ cần dự báo; đều biết trước được."""
    hour = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()  # Monday=0 ... Sunday=6
    month = index.month.to_numpy()
    day_of_year = index.dayofyear.to_numpy()

    out = pd.DataFrame(index=index)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    out["year_day_sin"] = np.sin(2 * np.pi * (day_of_year - 1) / 365.25)
    out["year_day_cos"] = np.cos(2 * np.pi * (day_of_year - 1) / 365.25)
    out["is_weekend"] = (dow >= 5).astype(float)
    return out


def load_and_prepare() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {DATA_PATH}. Hãy tải UCI Bike Sharing Dataset, "
            "giải nén và đặt hour.csv vào thư mục data/."
        )

    raw = pd.read_csv(DATA_PATH)
    required = {"dteday", "hr", "cnt", "temp", "atemp", "hum", "windspeed", "weathersit"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"hour.csv thiếu các cột bắt buộc: {sorted(missing)}")

    raw["datetime"] = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    raw = raw.sort_values("datetime").drop_duplicates("datetime").set_index("datetime")

    # Tạo trục thời gian liên tục theo giờ. Các giờ không có bản ghi sẽ là NaN,
    # tuyệt đối không tự coi là cnt=0.
    full_index = pd.date_range(raw.index.min(), raw.index.max(), freq="h")
    frame = raw.reindex(full_index)
    frame.index.name = "datetime"

    y = pd.to_numeric(frame["cnt"], errors="coerce").astype(float)
    calendar = make_calendar_features(frame.index)

    # Holiday/workingday là thông tin lịch đã biết trước. Chúng lấy từ bản ghi
    # của đúng ngày cần dự báo, không lấy bất kỳ biến kết quả nào.
    for col in ("holiday", "workingday"):
        if col in frame.columns:
            calendar[col] = pd.to_numeric(frame[col], errors="coerce")
        else:
            calendar[col] = np.nan

    # Thời tiết chỉ dùng giá trị đã quan sát ở quá khứ (t-1), không dùng
    # thời tiết thực tế của giờ t đang cần dự báo.
    weather = frame[["temp", "atemp", "hum", "windspeed", "weathersit"]].copy()
    for col in ["temp", "atemp", "hum", "windspeed", "weathersit"]:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")
    weather = weather.ffill()  # chỉ lan truyền thông tin từ quá khứ về sau

    # Tabular features: hàng tại thời điểm t dự báo cnt(t), chỉ dùng lịch t
    # và dữ liệu lịch sử <= t-1.
    tab = calendar.copy()
    for lag in (1, 24, 168):
        tab[f"cnt_lag_{lag}"] = y.shift(lag)
    shifted_cnt = y.shift(1)
    for win in (3, 6, 24, 168):
        tab[f"cnt_roll_mean_{win}"] = shifted_cnt.rolling(win, min_periods=win).mean()

    for col in ("temp", "atemp", "hum", "windspeed"):
        tab[f"{col}_lag_1"] = weather[col].shift(1)

    # One-hot weather category at t-1; không coi mã thời tiết là thang đo liên tục.
    weather_lag = weather["weathersit"].shift(1)
    for category in (1, 2, 3, 4):
        tab[f"weather_lag_1_{category}"] = (weather_lag == category).astype(float)

    # Sequence features cho LSTM/GRU: 24 giờ lịch sử, kết thúc tại t-1.
    seq = pd.DataFrame(index=frame.index)
    seq["cnt"] = y
    for col in ("temp", "atemp", "hum", "windspeed"):
        seq[col] = weather[col]
    for category in (1, 2, 3, 4):
        seq[f"weather_{category}"] = (weather["weathersit"] == category).astype(float)
    seq_time = make_calendar_features(frame.index)
    seq_time_cols = [
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "month_sin", "month_cos", "year_day_sin", "year_day_cos",
    ]
    seq = pd.concat([seq, seq_time[seq_time_cols]], axis=1)

    return tab, y, calendar, seq


def get_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float).reshape(-1), 0.0)
    smape = np.mean(2.0 * np.abs(y_true - y_pred) /
                    (np.abs(y_true) + np.abs(y_pred) + 1e-8)) * 100.0
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "sMAPE_%": float(smape),
        "R2": float(r2_score(y_true, y_pred)),
    }


def build_rnn(kind: str, window: int, n_seq_features: int, n_calendar_features: int) -> Model:
    seq_input = Input(shape=(window, n_seq_features), name="history_sequence")
    cal_input = Input(shape=(n_calendar_features,), name="known_future_calendar")

    if kind == "LSTM":
        hidden = LSTM(64, name="lstm_layer")(seq_input)
    elif kind == "GRU":
        hidden = GRU(64, name="gru_layer")(seq_input)
    else:
        raise ValueError("kind phải là LSTM hoặc GRU")

    merged = Concatenate()([hidden, cal_input])
    x = Dense(64, activation="relu")(merged)
    x = Dropout(0.15)(x)
    x = Dense(32, activation="relu")(x)
    output = Dense(1, name="next_hour_demand_scaled")(x)

    model = Model(inputs=[seq_input, cal_input], outputs=output)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])
    return model


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)

    tab, y, calendar, seq = load_and_prepare()
    full_index = tab.index
    n_time = len(full_index)
    train_cut = int(n_time * 0.70)
    val_cut = int(n_time * 0.90)
    train_boundary = full_index[train_cut]
    val_boundary = full_index[val_cut]

    # ----- Tabular input rows that have complete features and a real target.
    tab_valid = tab.notna().all(axis=1) & y.notna()
    tab_positions = set(np.flatnonzero(tab_valid.to_numpy()).tolist())

    # ----- Fit scalers for RNN using training-period observations only.
    seq_columns = list(seq.columns)
    train_seq_rows = seq.iloc[:train_cut].dropna()
    if train_seq_rows.empty:
        raise ValueError("Không đủ dữ liệu hợp lệ trong tập train để chuẩn hóa chuỗi.")
    seq_scaler = StandardScaler().fit(train_seq_rows[seq_columns])

    seq_scaled = np.full(seq.shape, np.nan, dtype=np.float32)
    seq_valid_rows = seq.notna().all(axis=1).to_numpy()
    if seq_valid_rows.any():
        seq_scaled[seq_valid_rows] = seq_scaler.transform(seq.loc[seq_valid_rows, seq_columns]).astype(np.float32)

    cal_columns = list(calendar.columns)
    train_cal_rows = calendar.iloc[:train_cut].dropna()
    cal_scaler = StandardScaler().fit(train_cal_rows[cal_columns])
    cal_scaled = np.full(calendar.shape, np.nan, dtype=np.float32)
    cal_valid_rows = calendar.notna().all(axis=1).to_numpy()
    if cal_valid_rows.any():
        cal_scaled[cal_valid_rows] = cal_scaler.transform(calendar.loc[cal_valid_rows, cal_columns]).astype(np.float32)

    y_train_raw = y.iloc[:train_cut].dropna().to_numpy().reshape(-1, 1)
    y_scaler = StandardScaler().fit(y_train_raw)
    y_scaled = np.full(n_time, np.nan, dtype=np.float32)
    y_valid = y.notna().to_numpy()
    y_scaled[y_valid] = y_scaler.transform(y.iloc[y_valid].to_numpy().reshape(-1, 1)).ravel().astype(np.float32)

    joblib.dump(
        {"seq_scaler": seq_scaler, "cal_scaler": cal_scaler, "y_scaler": y_scaler},
        ARTIFACTS_DIR / "scalers.joblib",
    )

    # Tạo cửa sổ: 24 giờ đã quan sát -> số lượt thuê tại giờ kế tiếp.
    seq_by_pos: dict[int, np.ndarray] = {}
    cal_by_pos: dict[int, np.ndarray] = {}
    for pos in range(WINDOW, n_time):
        hist = seq_scaled[pos - WINDOW:pos]
        future_cal = cal_scaled[pos]
        target = y_scaled[pos]
        if (np.isfinite(hist).all() and np.isfinite(future_cal).all() and np.isfinite(target)):
            seq_by_pos[pos] = hist
            cal_by_pos[pos] = future_cal

    # Giao các mốc thời gian hợp lệ để mọi mô hình được đánh giá trên cùng một giờ.
    common_positions = sorted(tab_positions.intersection(seq_by_pos.keys()))
    if len(common_positions) < 100:
        raise ValueError("Không đủ mẫu hợp lệ sau khi tạo lag/window. Hãy kiểm tra file hour.csv.")

    X_all = tab.iloc[common_positions].copy()
    y_all = y.iloc[common_positions].to_numpy(dtype=float)
    dates_all = full_index[common_positions]

    train_mask = np.array([p < train_cut for p in common_positions])
    val_mask = np.array([(p >= train_cut) and (p < val_cut) for p in common_positions])
    test_mask = np.array([p >= val_cut for p in common_positions])

    X_train, y_train = X_all.iloc[train_mask], y_all[train_mask]
    X_val, y_val = X_all.iloc[val_mask], y_all[val_mask]
    X_test, y_test = X_all.iloc[test_mask], y_all[test_mask]
    test_dates = dates_all[test_mask]

    if min(len(X_train), len(X_val), len(X_test)) == 0:
        raise ValueError("Một tập train/validation/test bị rỗng. Hãy kiểm tra dữ liệu.")

    print("Số mẫu chung (mọi mô hình):", len(common_positions))
    print("Train / Validation / Test:", len(X_train), len(X_val), len(X_test))
    print("Mốc train kết thúc:", train_boundary, "| validation kết thúc:", val_boundary)

    results: list[dict[str, float | str]] = []
    val_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}

    # Baseline đơn giản: lấy số lượt thuê giờ trước hoặc cùng giờ tuần trước.
    for name, col in (("Naive_last_hour", "cnt_lag_1"), ("Naive_last_week", "cnt_lag_168")):
        val_pred = np.maximum(X_val[col].to_numpy(), 0)
        test_pred = np.maximum(X_test[col].to_numpy(), 0)
        val_predictions[name] = val_pred
        test_predictions[name] = test_pred
        results.append({"Model": name, **{f"Val_{k}": v for k, v in get_metrics(y_val, val_pred).items()},
                        **{f"Test_{k}": v for k, v in get_metrics(y_test, test_pred).items()}})

    models = {
        "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_features=0.9, min_samples_leaf=2,
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500, max_depth=6, learning_rate=0.03,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
            objective="reg:squarederror", n_jobs=-1,
            random_state=RANDOM_STATE, verbosity=0,
        ),
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        joblib.dump(model, ARTIFACTS_DIR / f"{name.lower()}_model.joblib")
        val_pred = np.maximum(model.predict(X_val), 0)
        test_pred = np.maximum(model.predict(X_test), 0)
        val_predictions[name] = val_pred
        test_predictions[name] = test_pred
        results.append({"Model": name, **{f"Val_{k}": v for k, v in get_metrics(y_val, val_pred).items()},
                        **{f"Test_{k}": v for k, v in get_metrics(y_test, test_pred).items()}})

        if name in ("RandomForest", "XGBoost") and hasattr(model, "feature_importances_"):
            importance = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
            importance.head(20).to_csv(OUTPUT_DIR / f"{name.lower()}_feature_importance.csv", header=["importance"])

    # RNN arrays, cùng common_positions và cùng test timestamps với mô hình tabular.
    def select_seq(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        chosen = [p for p, keep in zip(common_positions, mask) if keep]
        xs = np.stack([seq_by_pos[p] for p in chosen]).astype(np.float32)
        xc = np.stack([cal_by_pos[p] for p in chosen]).astype(np.float32)
        yy = np.array([y_scaled[p] for p in chosen], dtype=np.float32)
        return xs, xc, yy

    seq_train, cal_train, y_train_scaled = select_seq(train_mask)
    seq_val, cal_val, y_val_scaled = select_seq(val_mask)
    seq_test, cal_test, y_test_scaled = select_seq(test_mask)

    for kind in ("LSTM", "GRU"):
        tf.keras.backend.clear_session()
        model = build_rnn(kind, WINDOW, seq_train.shape[2], cal_train.shape[1])
        early_stop = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
        model.fit(
            [seq_train, cal_train], y_train_scaled,
            validation_data=([seq_val, cal_val], y_val_scaled),
            epochs=60, batch_size=64, shuffle=False,
            callbacks=[early_stop], verbose=1,
        )
        val_pred_scaled = model.predict([seq_val, cal_val], verbose=0).reshape(-1, 1)
        test_pred_scaled = model.predict([seq_test, cal_test], verbose=0).reshape(-1, 1)
        val_pred = np.maximum(y_scaler.inverse_transform(val_pred_scaled).ravel(), 0)
        test_pred = np.maximum(y_scaler.inverse_transform(test_pred_scaled).ravel(), 0)
        val_predictions[kind] = val_pred
        test_predictions[kind] = test_pred
        results.append({"Model": kind, **{f"Val_{k}": v for k, v in get_metrics(y_val, val_pred).items()},
                        **{f"Test_{k}": v for k, v in get_metrics(y_test, test_pred).items()}})
        model.save(OUTPUT_DIR / f"{kind.lower()}_model.keras")

    # Bảng kết quả: dùng validation để lựa chọn/tinh chỉnh; test chỉ dùng báo cáo cuối.
    results_df = pd.DataFrame(results).sort_values("Val_MAE")
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    print("\nKẾT QUẢ SO SÁNH (xếp theo Val_MAE):")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nMô hình có Val_MAE tốt nhất:", results_df.iloc[0]["Model"])

    pred_df = pd.DataFrame({"datetime": test_dates, "actual_cnt": y_test})
    for name, pred in test_predictions.items():
        pred_df[f"pred_{name}"] = pred
    pred_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    # Đồ thị so sánh một đoạn đầu của tập test.
    best_model = str(results_df.iloc[0]["Model"])
    show_n = min(24 * 7, len(y_test))
    plt.figure(figsize=(14, 5))
    plt.plot(test_dates[:show_n], y_test[:show_n], label="Thực tế", linewidth=2)
    plt.plot(test_dates[:show_n], test_predictions[best_model][:show_n], label=f"Dự báo - {best_model}", linewidth=1.5)
    plt.title("Nhu cầu thuê xe: thực tế và dự báo trên tập test")
    plt.xlabel("Thời gian")
    plt.ylabel("Số lượt thuê")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    print(f"\nĐã lưu kết quả trong: {OUTPUT_DIR}")


    print("\n===== SỐ LƯỢNG MẪU DỮ LIỆU =====")
    print("Train:", len(y_train))
    print("Validation:", len(y_val))
    print("Test:", len(y_test))
    print("Tổng:", len(y_train) + len(y_val) + len(y_test))

if __name__ == "__main__":
    main()
