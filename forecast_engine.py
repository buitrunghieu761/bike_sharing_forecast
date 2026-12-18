"""Core forecasting engine, feature engineering, model persistence, and analytics
for the UCI Bike Sharing Demand Forecasting localhost application.

Strictly preserves the leakage-safe chronological design of main.py:
- Predicts cnt at hour t using only observations up to t-1 plus known calendar info at t.
- Never uses casual, registered, instant, or future weather at hour t as inputs.
- Chronological split: 70% train / 20% validation / 10% test (no shuffling).
- StandardScalers for LSTM/GRU are fit exclusively on the training period.
"""

from __future__ import annotations

import io
import json
import os
import threading
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "KERAS_HOME", str(Path(__file__).resolve().parent / "outputs" / ".keras")
)

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Concatenate, Dense, Dropout, GRU, Input, LSTM

from weather_service import (
    build_climatology_table,
    fetch_openmeteo_hourly,
    fetch_openweathermap_hourly,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "hour.csv"
OUTPUT_DIR = ROOT / "outputs"
EDA_DIR = OUTPUT_DIR / "eda"
ARTIFACTS_DIR = OUTPUT_DIR / "artifacts"

RANDOM_STATE = 42
WINDOW = 24

# UCI Bike Sharing Dataset physical normalization constants
TEMP_MAX_C = 41.0
ATEMP_MAX_C = 50.0
HUM_MAX_PCT = 100.0
WINDSPEED_MAX_KMH = 67.0

TABULAR_MODEL_NAMES = ("LinearRegression", "RandomForest", "XGBoost")
RNN_MODEL_NAMES = ("LSTM", "GRU")
ENSEMBLE_WEIGHTS = {"GRU": 0.25, "XGBoost": 0.55, "RandomForest": 0.20}
ALL_MODEL_NAMES = (
    "Ensemble",
    "GRU",
    "XGBoost",
    "RandomForest",
    "LSTM",
    "LinearRegression",
    "Naive_last_week",
    "Naive_last_hour",
)

WEATHER_LABELS = {
    1: "Quang đãng / Ít mây",
    2: "Có mây / Sương mù",
    3: "Mưa nhẹ / Tuyết nhẹ",
    4: "Mưa lớn / Thời tiết xấu",
}

SEASON_LABELS = {
    1: "Mùa xuân",
    2: "Mùa hạ",
    3: "Mùa thu",
    4: "Mùa đông",
}

WEEKDAY_LABELS_VI = {
    0: "Thứ Hai",
    1: "Thứ Ba",
    2: "Thứ Tư",
    3: "Thứ Năm",
    4: "Thứ Sáu",
    5: "Thứ Bảy",
    6: "Chủ Nhật",
}


def make_calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar features known in advance for the target hour."""
    hour = index.hour.to_numpy()
    dow = index.day_of_week.to_numpy()
    month = index.month.to_numpy()
    day_of_year = index.day_of_year.to_numpy()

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


def get_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, sMAPE (%), and R2 with non-negative clipping."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.maximum(np.asarray(y_pred, dtype=float).reshape(-1), 0.0)
    smape = (
        np.mean(
            2.0
            * np.abs(y_true - y_pred)
            / (np.abs(y_true) + np.abs(y_pred) + 1e-8)
        )
        * 100.0
    )
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "sMAPE_%": float(smape),
        "R2": float(r2_score(y_true, y_pred)),
    }


def build_rnn(
    kind: str, window: int, n_seq_features: int, n_calendar_features: int
) -> Model:
    """Build LSTM or GRU dual-input architecture matching main.py."""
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
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
        metrics=["mae"],
    )
    return model


def load_raw_frame() -> pd.DataFrame:
    """Load data/hour.csv and reindex to a continuous hourly grid."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {DATA_PATH}. Hãy đặt hour.csv vào thư mục data/."
        )
    raw = pd.read_csv(DATA_PATH)
    required = {"dteday", "hr", "cnt", "temp", "atemp", "hum", "windspeed", "weathersit"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"hour.csv thiếu các cột bắt buộc: {sorted(missing)}")

    raw["datetime"] = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    raw = raw.sort_values("datetime").drop_duplicates("datetime").set_index("datetime")
    full_index = pd.date_range(raw.index.min(), raw.index.max(), freq="h")
    frame = raw.reindex(full_index)
    frame.index.name = "datetime"
    return frame


def prepare_features_from_frame(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Generate leakage-safe tabular, target, calendar, and sequence DataFrames."""
    y = pd.to_numeric(frame["cnt"], errors="coerce").astype(float)
    calendar = make_calendar_features(frame.index)

    for col in ("holiday", "workingday"):
        if col in frame.columns:
            calendar[col] = pd.to_numeric(frame[col], errors="coerce")
        else:
            calendar[col] = np.nan

    weather = frame[["temp", "atemp", "hum", "windspeed", "weathersit"]].copy()
    for col in ("temp", "atemp", "hum", "windspeed", "weathersit"):
        weather[col] = pd.to_numeric(weather[col], errors="coerce")
    weather = weather.ffill()

    tab = calendar.copy()
    for lag in (1, 24, 168):
        tab[f"cnt_lag_{lag}"] = y.shift(lag)
    shifted_cnt = y.shift(1)
    for win in (3, 6, 24, 168):
        tab[f"cnt_roll_mean_{win}"] = shifted_cnt.rolling(win, min_periods=win).mean()

    for col in ("temp", "atemp", "hum", "windspeed"):
        tab[f"{col}_lag_1"] = weather[col].shift(1)

    weather_lag = weather["weathersit"].shift(1)
    for category in (1, 2, 3, 4):
        tab[f"weather_lag_1_{category}"] = (weather_lag == category).astype(float)

    seq = pd.DataFrame(index=frame.index)
    seq["cnt"] = y
    for col in ("temp", "atemp", "hum", "windspeed"):
        seq[col] = weather[col]
    for category in (1, 2, 3, 4):
        seq[f"weather_{category}"] = (weather["weathersit"] == category).astype(float)
    seq_time = make_calendar_features(frame.index)
    seq_time_cols = [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "year_day_sin",
        "year_day_cos",
    ]
    seq = pd.concat([seq, seq_time[seq_time_cols]], axis=1)

    return tab, y, calendar, seq


def build_tabular_models() -> dict[str, Any]:
    """Instantiate the exact tabular models used in main.py."""
    return {
        "LinearRegression": make_pipeline(StandardScaler(), LinearRegression()),
        "RandomForest": RandomForestRegressor(
            n_estimators=300,
            max_features=0.9,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbosity=0,
        ),
    }


def classify_demand_level(cnt_pred: float) -> dict[str, str]:
    """Translate predicted hourly bike count into operational staffing guidance."""
    if cnt_pred < 80:
        return {
            "level": "Thấp",
            "badge": "low",
            "advice": "Nhu cầu thấp (giờ đêm/sáng sớm hoặc thời tiết xấu). Phù hợp bảo trì, sạc pin và cân bằng trạm định kỳ.",
        }
    if cnt_pred < 220:
        return {
            "level": "Trung bình",
            "badge": "moderate",
            "advice": "Nhu cầu ổn định. Duy trì phân bổ xe tiêu chuẩn tại các trạm dân cư và ga trung chuyển.",
        }
    if cnt_pred < 420:
        return {
            "level": "Cao",
            "badge": "high",
            "advice": "Nhu cầu cao. Tăng cường điều phối xe dự phòng về các điểm văn phòng, trường học và công viên.",
        }
    return {
        "level": "Đột biến (Cao điểm)",
        "badge": "surge",
        "advice": "Giờ cao điểm cực đại! Cần đội xe tải trung chuyển trực tiếp bổ sung xe liên tục tại các trạm nút giao chính.",
    }


def physical_to_normalized(
    temp_c: float, atemp_c: float, hum_pct: float, windspeed_kmh: float
) -> dict[str, float]:
    """Convert real-world physical weather units into UCI [0, 1] normalized scale."""
    return {
        "temp": float(np.clip(temp_c / TEMP_MAX_C, 0.0, 1.0)),
        "atemp": float(np.clip(atemp_c / ATEMP_MAX_C, 0.0, 1.0)),
        "hum": float(np.clip(hum_pct / HUM_MAX_PCT, 0.0, 1.0)),
        "windspeed": float(np.clip(windspeed_kmh / WINDSPEED_MAX_KMH, 0.0, 1.0)),
    }


def normalized_to_physical(
    temp: float, atemp: float, hum: float, windspeed: float
) -> dict[str, float]:
    """Convert UCI [0, 1] weather values into real physical units."""
    return {
        "temp_c": round(float(temp) * TEMP_MAX_C, 1),
        "atemp_c": round(float(atemp) * ATEMP_MAX_C, 1),
        "hum_pct": round(float(hum) * HUM_MAX_PCT, 0),
        "windspeed_kmh": round(float(windspeed) * WINDSPEED_MAX_KMH, 1),
    }


class ForecastEngine:
    """Singleton-style engine serving trained models, analytics, and forecasts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.ready = False

        self.frame: pd.DataFrame | None = None
        self.tab: pd.DataFrame | None = None
        self.y: pd.Series | None = None
        self.calendar: pd.DataFrame | None = None
        self.seq: pd.DataFrame | None = None

        self.train_cut = 0
        self.val_cut = 0
        self.common_positions: list[int] = []
        self.train_mask: np.ndarray | None = None
        self.val_mask: np.ndarray | None = None
        self.test_mask: np.ndarray | None = None

        self.seq_scaler: StandardScaler | None = None
        self.cal_scaler: StandardScaler | None = None
        self.y_scaler: StandardScaler | None = None
        self.seq_columns: list[str] = []
        self.cal_columns: list[str] = []
        self.tab_columns: list[str] = []

        self.tabular_models: dict[str, Any] = {}
        self.rnn_models: dict[str, Model] = {}

        self.comparison_df: pd.DataFrame | None = None
        self.test_predictions_df: pd.DataFrame | None = None
        self.feature_importances: dict[str, list[dict[str, Any]]] = {}

        self.climatology_table: dict[tuple[int, int], dict[str, Any]] = {}
        self.baseline_table: dict[tuple[int, int, int], float] = {}
        self.hourly_residual_std: dict[str, dict[int, float]] = {}

    def initialize(self, force_retrain_tabular: bool = False) -> None:
        """Load dataset, ensure models/scalers exist, and cache evaluation tables."""
        with self._lock:
            warnings.filterwarnings("ignore", category=FutureWarning)
            OUTPUT_DIR.mkdir(exist_ok=True)
            ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

            self.frame = load_raw_frame()
            self.tab, self.y, self.calendar, self.seq = prepare_features_from_frame(self.frame)

            full_index = self.tab.index
            n_time = len(full_index)
            self.train_cut = int(n_time * 0.70)
            self.val_cut = int(n_time * 0.90)

            tab_valid = self.tab.notna().all(axis=1) & self.y.notna()
            tab_positions = set(np.flatnonzero(tab_valid.to_numpy()).tolist())

            self.seq_columns = list(self.seq.columns)
            self.cal_columns = list(self.calendar.columns)
            self.tab_columns = list(self.tab.columns)

            scalers_path = ARTIFACTS_DIR / "scalers.joblib"
            if scalers_path.exists() and not force_retrain_tabular:
                bundle = joblib.load(scalers_path)
                self.seq_scaler = bundle["seq_scaler"]
                self.cal_scaler = bundle["cal_scaler"]
                self.y_scaler = bundle["y_scaler"]
            else:
                train_seq_rows = self.seq.iloc[: self.train_cut].dropna()
                train_cal_rows = self.calendar.iloc[: self.train_cut].dropna()
                y_train_raw = self.y.iloc[: self.train_cut].dropna().to_numpy().reshape(-1, 1)
                self.seq_scaler = StandardScaler().fit(train_seq_rows[self.seq_columns])
                self.cal_scaler = StandardScaler().fit(train_cal_rows[self.cal_columns])
                self.y_scaler = StandardScaler().fit(y_train_raw)
                joblib.dump(
                    {
                        "seq_scaler": self.seq_scaler,
                        "cal_scaler": self.cal_scaler,
                        "y_scaler": self.y_scaler,
                    },
                    scalers_path,
                )

            seq_scaled = np.full(self.seq.shape, np.nan, dtype=np.float32)
            seq_valid_rows = self.seq.notna().all(axis=1).to_numpy()
            if seq_valid_rows.any():
                seq_scaled[seq_valid_rows] = self.seq_scaler.transform(
                    self.seq.loc[seq_valid_rows, self.seq_columns]
                ).astype(np.float32)

            cal_scaled = np.full(self.calendar.shape, np.nan, dtype=np.float32)
            cal_valid_rows = self.calendar.notna().all(axis=1).to_numpy()
            if cal_valid_rows.any():
                cal_scaled[cal_valid_rows] = self.cal_scaler.transform(
                    self.calendar.loc[cal_valid_rows, self.cal_columns]
                ).astype(np.float32)

            y_scaled = np.full(n_time, np.nan, dtype=np.float32)
            y_valid = self.y.notna().to_numpy()
            y_scaled[y_valid] = (
                self.y_scaler.transform(self.y.iloc[y_valid].to_numpy().reshape(-1, 1))
                .ravel()
                .astype(np.float32)
            )

            seq_by_pos: dict[int, np.ndarray] = {}
            cal_by_pos: dict[int, np.ndarray] = {}
            for pos in range(WINDOW, n_time):
                hist = seq_scaled[pos - WINDOW : pos]
                future_cal = cal_scaled[pos]
                target = y_scaled[pos]
                if (
                    np.isfinite(hist).all()
                    and np.isfinite(future_cal).all()
                    and np.isfinite(target)
                ):
                    seq_by_pos[pos] = hist
                    cal_by_pos[pos] = future_cal

            self.common_positions = sorted(tab_positions.intersection(seq_by_pos.keys()))
            self.train_mask = np.array([p < self.train_cut for p in self.common_positions])
            self.val_mask = np.array(
                [(p >= self.train_cut) and (p < self.val_cut) for p in self.common_positions]
            )
            self.test_mask = np.array([p >= self.val_cut for p in self.common_positions])

            X_all = self.tab.iloc[self.common_positions].copy()
            y_all = self.y.iloc[self.common_positions].to_numpy(dtype=float)
            X_train, y_train = X_all.iloc[self.train_mask], y_all[self.train_mask]
            X_val, y_val = X_all.iloc[self.val_mask], y_all[self.val_mask]
            X_test, y_test = X_all.iloc[self.test_mask], y_all[self.test_mask]

            # Load or train tabular models
            self.tabular_models = {}
            default_models = build_tabular_models()
            any_tabular_trained = False
            for name, template in default_models.items():
                model_path = ARTIFACTS_DIR / f"{name.lower()}_model.joblib"
                if model_path.exists() and not force_retrain_tabular:
                    self.tabular_models[name] = joblib.load(model_path)
                else:
                    template.fit(X_train, y_train)
                    joblib.dump(template, model_path)
                    self.tabular_models[name] = template
                    any_tabular_trained = True

            # Load or train RNN models
            self.rnn_models = {}
            any_rnn_trained = False
            for kind in RNN_MODEL_NAMES:
                keras_path = OUTPUT_DIR / f"{kind.lower()}_model.keras"
                if keras_path.exists():
                    self.rnn_models[kind] = tf.keras.models.load_model(keras_path)
                else:
                    self.rnn_models[kind] = self._train_single_rnn(
                        kind, seq_by_pos, cal_by_pos, y_scaled
                    )
                    self.rnn_models[kind].save(keras_path)
                    any_rnn_trained = True

            # Load or compute comparison & test_predictions & feature importances
            comp_path = OUTPUT_DIR / "model_comparison.csv"
            pred_path = OUTPUT_DIR / "test_predictions.csv"
            if (
                comp_path.exists()
                and pred_path.exists()
                and not force_retrain_tabular
                and not any_rnn_trained
            ):
                self.comparison_df = pd.read_csv(comp_path)
                self.test_predictions_df = pd.read_csv(pred_path)
            else:
                self._evaluate_and_save_reports(
                    X_val,
                    y_val,
                    X_test,
                    y_test,
                    full_index[self.common_positions][self.test_mask],
                    seq_by_pos,
                    cal_by_pos,
                    y_scaled,
                )

            self._load_feature_importances(X_train.columns)
            self._build_realtime_statistics(X_val, y_val, seq_by_pos, cal_by_pos)
            self.ready = True

    def _build_realtime_statistics(
        self,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        seq_by_pos: dict[int, np.ndarray],
        cal_by_pos: dict[int, np.ndarray],
    ) -> None:
        """Build climatology defaults, historical hourly baselines, Ensemble metrics, and residual stds."""
        assert (
            self.frame is not None
            and self.test_predictions_df is not None
            and self.comparison_df is not None
            and self.val_mask is not None
            and self.y_scaler is not None
        )
        self.climatology_table = build_climatology_table(self.frame)

        obs = self.frame.dropna(subset=["cnt"]).copy()
        obs["month"] = obs.index.month
        obs["is_weekend"] = (obs.index.dayofweek >= 5).astype(int)
        obs["hr"] = obs.index.hour
        grp = obs.groupby(["month", "is_weekend", "hr"])["cnt"].mean()
        self.baseline_table = {
            (int(m), int(wk), int(h)): round(float(v), 1)
            for (m, wk, h), v in grp.items()
        }

        # Add Ensemble column in memory to test_predictions_df and compute exact Val & Test metrics
        df_tp = self.test_predictions_df.copy()
        if all(f"pred_{m}" in df_tp.columns for m in ENSEMBLE_WEIGHTS):
            df_tp["pred_Ensemble"] = sum(
                w * df_tp[f"pred_{m}"] for m, w in ENSEMBLE_WEIGHTS.items()
            )
            self.test_predictions_df = df_tp

            # Compute exact Ensemble Val predictions
            chosen_val = [p for p, keep in zip(self.common_positions, self.val_mask) if keep]
            seq_val = np.stack([seq_by_pos[p] for p in chosen_val]).astype(np.float32)
            cal_val = np.stack([cal_by_pos[p] for p in chosen_val]).astype(np.float32)
            gru_val_s = self.rnn_models["GRU"].predict([seq_val, cal_val], verbose=0).reshape(-1, 1)
            gru_val = np.maximum(self.y_scaler.inverse_transform(gru_val_s).ravel(), 0.0)
            xgb_val = np.maximum(self.tabular_models["XGBoost"].predict(X_val), 0.0)
            rf_val = np.maximum(self.tabular_models["RandomForest"].predict(X_val), 0.0)
            ens_val = (
                ENSEMBLE_WEIGHTS["GRU"] * gru_val
                + ENSEMBLE_WEIGHTS["XGBoost"] * xgb_val
                + ENSEMBLE_WEIGHTS["RandomForest"] * rf_val
            )
            ens_test = df_tp["pred_Ensemble"].to_numpy(dtype=float)
            y_test = df_tp["actual_cnt"].to_numpy(dtype=float)

            if "Ensemble" not in set(self.comparison_df["Model"]):
                ens_row = {
                    "Model": "Ensemble",
                    **{f"Val_{k}": v for k, v in get_metrics(y_val, ens_val).items()},
                    **{f"Test_{k}": v for k, v in get_metrics(y_test, ens_test).items()},
                }
                self.comparison_df = (
                    pd.concat([self.comparison_df, pd.DataFrame([ens_row])], ignore_index=True)
                    .sort_values("Val_MAE")
                    .reset_index(drop=True)
                )

        df_tp["_hr"] = pd.to_datetime(df_tp["datetime"]).dt.hour
        self.hourly_residual_std = {}
        for model in ("Ensemble", "GRU", "XGBoost", "RandomForest", "LSTM", "LinearRegression"):
            col = f"pred_{model}"
            if col not in df_tp.columns:
                continue
            err = df_tp[col] - df_tp["actual_cnt"]
            by_hr = err.groupby(df_tp["_hr"]).std().fillna(err.std())
            self.hourly_residual_std[model] = {
                int(h): float(max(by_hr.get(h, err.std()), 8.0)) for h in range(24)
            }

    def _train_single_rnn(
        self,
        kind: str,
        seq_by_pos: dict[int, np.ndarray],
        cal_by_pos: dict[int, np.ndarray],
        y_scaled: np.ndarray,
    ) -> Model:
        assert self.train_mask is not None and self.val_mask is not None
        np.random.seed(RANDOM_STATE)
        tf.random.set_seed(RANDOM_STATE)
        tf.keras.backend.clear_session()

        def select(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            chosen = [p for p, keep in zip(self.common_positions, mask) if keep]
            xs = np.stack([seq_by_pos[p] for p in chosen]).astype(np.float32)
            xc = np.stack([cal_by_pos[p] for p in chosen]).astype(np.float32)
            yy = np.array([y_scaled[p] for p in chosen], dtype=np.float32)
            return xs, xc, yy

        seq_train, cal_train, y_train_s = select(self.train_mask)
        seq_val, cal_val, y_val_s = select(self.val_mask)

        model = build_rnn(kind, WINDOW, seq_train.shape[2], cal_train.shape[1])
        early_stop = EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        )
        model.fit(
            [seq_train, cal_train],
            y_train_s,
            validation_data=([seq_val, cal_val], y_val_s),
            epochs=60,
            batch_size=64,
            shuffle=False,
            callbacks=[early_stop],
            verbose=0,
        )
        return model

    def _evaluate_and_save_reports(
        self,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        X_test: pd.DataFrame,
        y_test: np.ndarray,
        test_dates: pd.DatetimeIndex,
        seq_by_pos: dict[int, np.ndarray],
        cal_by_pos: dict[int, np.ndarray],
        y_scaled: np.ndarray,
    ) -> None:
        assert (
            self.val_mask is not None
            and self.test_mask is not None
            and self.y_scaler is not None
        )
        results: list[dict[str, Any]] = []
        test_preds: dict[str, np.ndarray] = {}

        for name, col in (
            ("Naive_last_hour", "cnt_lag_1"),
            ("Naive_last_week", "cnt_lag_168"),
        ):
            vp = np.maximum(X_val[col].to_numpy(), 0.0)
            tp = np.maximum(X_test[col].to_numpy(), 0.0)
            test_preds[name] = tp
            results.append(
                {
                    "Model": name,
                    **{f"Val_{k}": v for k, v in get_metrics(y_val, vp).items()},
                    **{f"Test_{k}": v for k, v in get_metrics(y_test, tp).items()},
                }
            )

        for name, model in self.tabular_models.items():
            vp = np.maximum(model.predict(X_val), 0.0)
            tp = np.maximum(model.predict(X_test), 0.0)
            test_preds[name] = tp
            results.append(
                {
                    "Model": name,
                    **{f"Val_{k}": v for k, v in get_metrics(y_val, vp).items()},
                    **{f"Test_{k}": v for k, v in get_metrics(y_test, tp).items()},
                }
            )

        def select(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            chosen = [p for p, keep in zip(self.common_positions, mask) if keep]
            xs = np.stack([seq_by_pos[p] for p in chosen]).astype(np.float32)
            xc = np.stack([cal_by_pos[p] for p in chosen]).astype(np.float32)
            return xs, xc

        seq_val, cal_val = select(self.val_mask)
        seq_test, cal_test = select(self.test_mask)

        for kind, model in self.rnn_models.items():
            vp_s = model.predict([seq_val, cal_val], verbose=0).reshape(-1, 1)
            tp_s = model.predict([seq_test, cal_test], verbose=0).reshape(-1, 1)
            vp = np.maximum(self.y_scaler.inverse_transform(vp_s).ravel(), 0.0)
            tp = np.maximum(self.y_scaler.inverse_transform(tp_s).ravel(), 0.0)
            test_preds[kind] = tp
            results.append(
                {
                    "Model": kind,
                    **{f"Val_{k}": v for k, v in get_metrics(y_val, vp).items()},
                    **{f"Test_{k}": v for k, v in get_metrics(y_test, tp).items()},
                }
            )

        self.comparison_df = pd.DataFrame(results).sort_values("Val_MAE").reset_index(drop=True)
        self.comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

        pred_df = pd.DataFrame({"datetime": test_dates, "actual_cnt": y_test})
        for name, pred in test_preds.items():
            pred_df[f"pred_{name}"] = pred
        self.test_predictions_df = pred_df
        pred_df.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    def _load_feature_importances(self, columns: pd.Index) -> None:
        self.feature_importances = {}
        for name in ("RandomForest", "XGBoost"):
            csv_path = OUTPUT_DIR / f"{name.lower()}_feature_importance.csv"
            model = self.tabular_models.get(name)
            if csv_path.exists():
                imp_df = pd.read_csv(csv_path)
                feat_col = imp_df.columns[0]
                self.feature_importances[name] = [
                    {"feature": str(row[feat_col]), "importance": float(row["importance"])}
                    for _, row in imp_df.iterrows()
                ]
            elif model is not None and hasattr(model, "feature_importances_"):
                series = pd.Series(model.feature_importances_, index=columns).sort_values(
                    ascending=False
                )
                series.head(20).to_csv(csv_path, header=["importance"])
                self.feature_importances[name] = [
                    {"feature": str(idx), "importance": float(val)}
                    for idx, val in series.head(20).items()
                ]

    # ------------------------------------------------------------------
    # Public API Query Methods
    # ------------------------------------------------------------------

    def get_overview(self) -> dict[str, Any]:
        assert (
            self.frame is not None
            and self.comparison_df is not None
            and self.train_mask is not None
            and self.val_mask is not None
            and self.test_mask is not None
        )
        full_index = self.frame.index
        observed_cnt = self.frame["cnt"].dropna()
        best_val = self.comparison_df.sort_values("Val_MAE").iloc[0]
        best_test = self.comparison_df.sort_values("Test_MAE").iloc[0]

        eda_files = sorted([p.name for p in EDA_DIR.glob("*.png")]) if EDA_DIR.exists() else []
        artifacts = {
            "gru_keras": (OUTPUT_DIR / "gru_model.keras").exists(),
            "lstm_keras": (OUTPUT_DIR / "lstm_model.keras").exists(),
            "xgboost_joblib": (ARTIFACTS_DIR / "xgboost_model.joblib").exists(),
            "randomforest_joblib": (ARTIFACTS_DIR / "randomforest_model.joblib").exists(),
            "linearregression_joblib": (ARTIFACTS_DIR / "linearregression_model.joblib").exists(),
            "scalers_joblib": (ARTIFACTS_DIR / "scalers.joblib").exists(),
        }

        return {
            "dataset": {
                "source": "UCI Machine Learning Repository (ID 275 - Bike Sharing Dataset)",
                "total_observed_rows": int(len(observed_cnt)),
                "continuous_grid_hours": int(len(full_index)),
                "missing_hours": int(len(full_index) - len(observed_cnt)),
                "valid_common_samples": int(len(self.common_positions)),
                "start_datetime": str(full_index.min()),
                "end_datetime": str(full_index.max()),
                "mean_cnt": round(float(observed_cnt.mean()), 2),
                "median_cnt": round(float(observed_cnt.median()), 2),
                "max_cnt": int(observed_cnt.max()),
                "min_cnt": int(observed_cnt.min()),
            },
            "splits": {
                "train_count": int(self.train_mask.sum()),
                "val_count": int(self.val_mask.sum()),
                "test_count": int(self.test_mask.sum()),
                "train_end": str(full_index[self.train_cut]),
                "val_end": str(full_index[self.val_cut]),
                "test_start": str(
                    self.test_predictions_df["datetime"].iloc[0]
                    if self.test_predictions_df is not None
                    else full_index[self.val_cut]
                ),
                "test_end": str(
                    self.test_predictions_df["datetime"].iloc[-1]
                    if self.test_predictions_df is not None
                    else full_index[-1]
                ),
            },
            "best_val_model": {
                "Model": str(best_val["Model"]),
                "Val_MAE": round(float(best_val["Val_MAE"]), 2),
                "Val_R2": round(float(best_val["Val_R2"]), 4),
                "Test_MAE": round(float(best_val["Test_MAE"]), 2),
                "Test_R2": round(float(best_val["Test_R2"]), 4),
            },
            "best_test_model": {
                "Model": str(best_test["Model"]),
                "Test_MAE": round(float(best_test["Test_MAE"]), 2),
                "Test_RMSE": round(float(best_test["Test_RMSE"]), 2),
                "Test_R2": round(float(best_test["Test_R2"]), 4),
                "Test_sMAPE_%": round(float(best_test["Test_sMAPE_%"]), 2),
            },
            "artifacts": artifacts,
            "eda_charts_count": len(eda_files),
            "eda_charts": eda_files,
            "available_models": list(ALL_MODEL_NAMES),
        }

    def get_model_comparison(self) -> dict[str, Any]:
        assert self.comparison_df is not None
        rows = self.comparison_df.to_dict(orient="records")
        return {
            "models": rows,
            "feature_importances": self.feature_importances,
        }

    def get_test_series(
        self, start: str | None = None, end: str | None = None, limit: int = 168
    ) -> dict[str, Any]:
        assert self.test_predictions_df is not None
        df = self.test_predictions_df.copy()
        df["_dt"] = pd.to_datetime(df["datetime"])

        if start:
            df = df[df["_dt"] >= pd.to_datetime(start)]
        if end:
            df = df[df["_dt"] <= pd.to_datetime(end)]
        if limit and limit > 0 and not (start and end):
            df = df.iloc[:limit]

        df = df.drop(columns=["_dt"])
        return {
            "count": int(len(df)),
            "min_datetime": str(self.test_predictions_df["datetime"].iloc[0]),
            "max_datetime": str(self.test_predictions_df["datetime"].iloc[-1]),
            "total_test_rows": int(len(self.test_predictions_df)),
            "records": df.to_dict(orient="records"),
        }

    def get_residuals(self, model_name: str = "XGBoost") -> dict[str, Any]:
        assert self.test_predictions_df is not None
        col = f"pred_{model_name}"
        if col not in self.test_predictions_df.columns:
            raise ValueError(f"Không tìm thấy cột dự báo cho mô hình: {model_name}")

        df = self.test_predictions_df.copy()
        df["_dt"] = pd.to_datetime(df["datetime"])
        df["hr"] = df["_dt"].dt.hour
        df["is_weekend"] = df["_dt"].dt.dayofweek >= 5
        df["error"] = df[col] - df["actual_cnt"]
        df["abs_error"] = df["error"].abs()

        # Histogram of residuals
        counts, bin_edges = np.histogram(df["error"].to_numpy(), bins=24)
        hist = [
            {
                "label": f"{bin_edges[i]:.0f}..{bin_edges[i+1]:.0f}",
                "mid": round(float((bin_edges[i] + bin_edges[i + 1]) / 2), 1),
                "count": int(counts[i]),
            }
            for i in range(len(counts))
        ]

        # By hour
        hourly = (
            df.groupby("hr")
            .agg(
                mae=("abs_error", "mean"),
                bias=("error", "mean"),
                actual_mean=("actual_cnt", "mean"),
                pred_mean=(col, "mean"),
            )
            .reindex(range(24))
        )
        by_hour = [
            {
                "hr": int(hr),
                "mae": round(float(row["mae"]), 2),
                "bias": round(float(row["bias"]), 2),
                "actual_mean": round(float(row["actual_mean"]), 2),
                "pred_mean": round(float(row["pred_mean"]), 2),
            }
            for hr, row in hourly.iterrows()
        ]

        # Scatter sample (up to 350 points evenly spaced)
        step = max(1, len(df) // 350)
        scatter_df = df.iloc[::step]
        scatter = [
            {
                "actual": round(float(r["actual_cnt"]), 1),
                "predicted": round(float(r[col]), 1),
                "datetime": str(r["datetime"]),
            }
            for _, r in scatter_df.iterrows()
        ]

        metrics = get_metrics(df["actual_cnt"].to_numpy(), df[col].to_numpy())
        return {
            "model": model_name,
            "metrics": metrics,
            "bias_mean": round(float(df["error"].mean()), 2),
            "error_std": round(float(df["error"].std()), 2),
            "p95_abs_error": round(float(np.percentile(df["abs_error"], 95)), 2),
            "histogram": hist,
            "by_hour": by_hour,
            "scatter": scatter,
        }

    def get_eda_analytics(
        self, year: str = "all", season: str = "all", workingday: str = "all"
    ) -> dict[str, Any]:
        assert self.frame is not None
        df = self.frame.dropna(subset=["cnt"]).copy()
        df["dt"] = df.index
        df["year"] = df["dt"].dt.year
        df["month"] = df["dt"].dt.month
        df["dow"] = df["dt"].dt.dayofweek
        df["hr"] = df["dt"].dt.hour

        if year != "all":
            df = df[df["year"] == int(year)]
        if season != "all" and "season" in df.columns:
            df = df[df["season"] == int(season)]
        if workingday != "all" and "workingday" in df.columns:
            df = df[df["workingday"] == int(workingday)]

        if df.empty:
            raise ValueError("Không có bản ghi nào khớp bộ lọc EDA đã chọn.")

        # Hourly profile split by workingday vs non-workingday
        work_df = df[df["workingday"] == 1].groupby("hr")["cnt"].mean().reindex(range(24))
        off_df = df[df["workingday"] == 0].groupby("hr")["cnt"].mean().reindex(range(24))
        all_hr = df.groupby("hr")["cnt"].mean().reindex(range(24))
        casual_hr = (
            df.groupby("hr")["casual"].mean().reindex(range(24))
            if "casual" in df.columns
            else pd.Series(0, index=range(24))
        )
        reg_hr = (
            df.groupby("hr")["registered"].mean().reindex(range(24))
            if "registered" in df.columns
            else pd.Series(0, index=range(24))
        )

        hourly_profile = [
            {
                "hr": int(h),
                "all": round(float(all_hr.iloc[h]), 1) if pd.notna(all_hr.iloc[h]) else None,
                "workingday": round(float(work_df.iloc[h]), 1) if pd.notna(work_df.iloc[h]) else None,
                "weekend_holiday": round(float(off_df.iloc[h]), 1) if pd.notna(off_df.iloc[h]) else None,
                "casual": round(float(casual_hr.iloc[h]), 1) if pd.notna(casual_hr.iloc[h]) else 0.0,
                "registered": round(float(reg_hr.iloc[h]), 1) if pd.notna(reg_hr.iloc[h]) else 0.0,
            }
            for h in range(24)
        ]

        # Monthly average
        monthly_grp = df.groupby("month")["cnt"].mean().reindex(range(1, 13))
        monthly_profile = [
            {
                "month": int(m),
                "label": f"Tháng {m}",
                "avg_cnt": round(float(monthly_grp.loc[m]), 1)
                if pd.notna(monthly_grp.loc[m])
                else 0.0,
            }
            for m in range(1, 13)
        ]

        # Seasonal average
        season_grp = df.groupby("season")["cnt"].mean().reindex([1, 2, 3, 4])
        season_profile = [
            {
                "season": int(s),
                "label": SEASON_LABELS[s],
                "avg_cnt": round(float(season_grp.loc[s]), 1)
                if pd.notna(season_grp.loc[s])
                else 0.0,
            }
            for s in (1, 2, 3, 4)
        ]

        # Weather situation average
        weather_grp = df.groupby("weathersit")["cnt"].agg(["mean", "count"]).reindex([1, 2, 3, 4])
        weather_profile = [
            {
                "weathersit": int(w),
                "label": WEATHER_LABELS[w],
                "avg_cnt": round(float(weather_grp.loc[w, "mean"]), 1)
                if pd.notna(weather_grp.loc[w, "mean"])
                else 0.0,
                "hours": int(weather_grp.loc[w, "count"])
                if pd.notna(weather_grp.loc[w, "count"])
                else 0,
            }
            for w in (1, 2, 3, 4)
        ]

        # Weekday x Hour heatmap matrix
        piv = df.pivot_table(index="dow", columns="hr", values="cnt", aggfunc="mean")
        piv = piv.reindex(index=range(7), columns=range(24))
        heatmap = [
            {
                "dow": int(d),
                "label": WEEKDAY_LABELS_VI[d],
                "hours": [
                    round(float(piv.loc[d, h]), 1) if pd.notna(piv.loc[d, h]) else 0.0
                    for h in range(24)
                ],
            }
            for d in range(7)
        ]

        # Daily demand + 7-day rolling mean
        daily = df["cnt"].resample("D").mean().dropna()
        roll7 = daily.rolling(7, min_periods=1).mean()
        daily_trend = [
            {
                "date": dt.strftime("%Y-%m-%d"),
                "daily_avg": round(float(val), 1),
                "rolling_7d": round(float(roll7.loc[dt]), 1),
            }
            for dt, val in daily.items()
        ]

        # Correlation matrix (strictly excluding instant, casual, registered)
        corr_cols = ["cnt", "temp", "atemp", "hum", "windspeed", "hr", "dow", "month", "workingday", "holiday"]
        corr_cols = [c for c in corr_cols if c in df.columns]
        corr_mat = df[corr_cols].corr().fillna(0.0)
        correlation = {
            "columns": corr_cols,
            "matrix": [
                [round(float(corr_mat.iloc[i, j]), 3) for j in range(len(corr_cols))]
                for i in range(len(corr_cols))
            ],
        }

        return {
            "filtered_rows": int(len(df)),
            "summary": {
                "mean": round(float(df["cnt"].mean()), 1),
                "std": round(float(df["cnt"].std()), 1),
                "median": round(float(df["cnt"].median()), 1),
                "q25": round(float(df["cnt"].quantile(0.25)), 1),
                "q75": round(float(df["cnt"].quantile(0.75)), 1),
                "max": int(df["cnt"].max()),
                "avg_temp_c": round(float(df["temp"].mean() * TEMP_MAX_C), 1),
                "avg_hum_pct": round(float(df["hum"].mean() * HUM_MAX_PCT), 1),
            },
            "hourly_profile": hourly_profile,
            "monthly_profile": monthly_profile,
            "season_profile": season_profile,
            "weather_profile": weather_profile,
            "heatmap": heatmap,
            "daily_trend": daily_trend,
            "correlation": correlation,
        }

    # ------------------------------------------------------------------
    # History Buffer & Feature Builder for Live / Multi-step Inference
    # ------------------------------------------------------------------

    def _resolve_history_window(
        self, target_dt: pd.Timestamp, reference_dt: pd.Timestamp | None = None
    ) -> tuple[pd.DataFrame, bool]:
        """Return a continuous 168-hour DataFrame ending at target_dt - 1h.

        If target_dt is inside data/hour.csv with sufficient history, uses exact
        historical records ending at target_dt - 1h (100% parity with main.py).
        Otherwise, anchors 168 hours from reference_dt (or the end of dataset)
        and re-indexes timestamps to align smoothly up to target_dt - 1h.
        """
        assert self.frame is not None
        frame = self.frame
        prev_dt = target_dt - pd.Timedelta(hours=1)

        if (
            prev_dt in frame.index
            and (target_dt - pd.Timedelta(hours=168)) in frame.index
        ):
            hist = frame.loc[
                target_dt - pd.Timedelta(hours=168) : prev_dt
            ].copy()
            if len(hist) == 168 and hist["cnt"].notna().sum() >= 140:
                # Forward-fill small gaps only in fallback mode; keep exact if complete
                return hist, True

        # Fallback / Future scenario: take 168h ending at reference_dt (or last available)
        if reference_dt is not None and reference_dt in frame.index:
            anchor_end = reference_dt
        else:
            anchor_end = frame.index.max()

        anchor_start = anchor_end - pd.Timedelta(hours=167)
        if anchor_start < frame.index.min():
            anchor_start = frame.index.min()
            anchor_end = anchor_start + pd.Timedelta(hours=167)

        hist = frame.loc[anchor_start:anchor_end].copy()
        # Ensure clean numeric values for future simulation
        for col in ("cnt", "temp", "atemp", "hum", "windspeed", "weathersit"):
            hist[col] = pd.to_numeric(hist[col], errors="coerce").ffill().bfill()

        new_idx = pd.date_range(
            end=prev_dt, periods=len(hist), freq="h"
        )
        hist.index = new_idx
        hist.index.name = "datetime"
        return hist, False

    def _build_single_step_inputs(
        self,
        hist_168: pd.DataFrame,
        target_dt: pd.Timestamp,
        holiday: int,
        workingday: int,
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, float]]:
        """Construct tabular row, scaled 24h seq tensor, scaled calendar vector,
        and naive baselines for predicting cnt at target_dt from hist_168 (ending at t-1).
        """
        assert (
            self.seq_scaler is not None
            and self.cal_scaler is not None
            and self.tab_columns
        )
        prev_dt = target_dt - pd.Timedelta(hours=1)
        if len(hist_168) < 168:
            raise ValueError("Cần ít nhất 168 giờ lịch sử để tính lag 168h và rolling mean.")

        cnt_series = pd.to_numeric(hist_168["cnt"], errors="coerce")
        if cnt_series.iloc[-24:].isna().any() or cnt_series.isna().any():
            raise ValueError(
                "Cửa sổ 168 giờ trước thời điểm dự báo có giờ thiếu dữ liệu (NaN) trong hour.csv."
            )

        weather_df = hist_168[["temp", "atemp", "hum", "windspeed", "weathersit"]].ffill()
        last_weather = weather_df.iloc[-1]

        # Calendar for target_dt
        cal_df = make_calendar_features(pd.DatetimeIndex([target_dt]))
        cal_df["holiday"] = float(holiday)
        cal_df["workingday"] = float(workingday)

        # Tabular row
        row: dict[str, float] = {col: float(cal_df[col].iloc[0]) for col in cal_df.columns}
        row["cnt_lag_1"] = float(cnt_series.iloc[-1])
        row["cnt_lag_24"] = float(cnt_series.iloc[-24])
        row["cnt_lag_168"] = float(cnt_series.iloc[-168])
        row["cnt_roll_mean_3"] = float(cnt_series.iloc[-3:].mean())
        row["cnt_roll_mean_6"] = float(cnt_series.iloc[-6:].mean())
        row["cnt_roll_mean_24"] = float(cnt_series.iloc[-24:].mean())
        row["cnt_roll_mean_168"] = float(cnt_series.iloc[-168:].mean())

        for col in ("temp", "atemp", "hum", "windspeed"):
            row[f"{col}_lag_1"] = float(last_weather[col])

        w_cat = int(round(float(last_weather["weathersit"])))
        for cat in (1, 2, 3, 4):
            row[f"weather_lag_1_{cat}"] = 1.0 if w_cat == cat else 0.0

        X_row = pd.DataFrame([row])[self.tab_columns]

        # 24h sequence ending at prev_dt
        seq_slice = hist_168.iloc[-WINDOW:].copy()
        seq_feat = pd.DataFrame(index=seq_slice.index)
        seq_feat["cnt"] = pd.to_numeric(seq_slice["cnt"], errors="coerce").astype(float)
        seq_w = seq_slice[["temp", "atemp", "hum", "windspeed", "weathersit"]].ffill()
        for col in ("temp", "atemp", "hum", "windspeed"):
            seq_feat[col] = seq_w[col].astype(float)
        for cat in (1, 2, 3, 4):
            seq_feat[f"weather_{cat}"] = (seq_w["weathersit"].round() == cat).astype(float)
        seq_time = make_calendar_features(seq_slice.index)
        for c in (
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
            "year_day_sin",
            "year_day_cos",
        ):
            seq_feat[c] = seq_time[c]

        seq_scaled = (
            self.seq_scaler.transform(seq_feat[self.seq_columns])
            .astype(np.float32)
            .reshape(1, WINDOW, len(self.seq_columns))
        )
        cal_scaled = (
            self.cal_scaler.transform(cal_df[self.cal_columns])
            .astype(np.float32)
            .reshape(1, len(self.cal_columns))
        )

        naive = {
            "Naive_last_hour": max(row["cnt_lag_1"], 0.0),
            "Naive_last_week": max(row["cnt_lag_168"], 0.0),
        }
        return X_row, seq_scaled, cal_scaled, naive

    def _predict_all_models_step(
        self, X_row: pd.DataFrame, seq_scaled: np.ndarray, cal_scaled: np.ndarray, naive: dict[str, float]
    ) -> dict[str, float]:
        assert self.y_scaler is not None
        preds: dict[str, float] = {}
        for name, model in self.tabular_models.items():
            preds[name] = round(float(max(model.predict(X_row)[0], 0.0)), 1)
        for kind, model in self.rnn_models.items():
            s = model.predict([seq_scaled, cal_scaled], verbose=0).reshape(-1, 1)
            val = float(self.y_scaler.inverse_transform(s).ravel()[0])
            preds[kind] = round(max(val, 0.0), 1)
        preds.update({k: round(v, 1) for k, v in naive.items()})
        return preds

    def predict_next_hour(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.frame is not None
        target_dt = pd.to_datetime(payload["target_datetime"]).floor("h")
        ref_raw = payload.get("reference_datetime")
        ref_dt = pd.to_datetime(ref_raw).floor("h") if ref_raw else None

        hist_168, exact_from_dataset = self._resolve_history_window(target_dt, ref_dt)

        # If exact dataset history has missing hours (gaps in UCI data), fill gently only if user requested overrides or fallback
        if hist_168["cnt"].isna().any():
            # For exact timestamps inside UCI where an earlier hour was missing (e.g. 2012-10-29 hurricane Sandy gap)
            hist_168["cnt"] = hist_168["cnt"].ffill().bfill()
            for col in ("temp", "atemp", "hum", "windspeed", "weathersit"):
                hist_168[col] = hist_168[col].ffill().bfill()
            exact_from_dataset = False

        # Determine calendar holiday/workingday
        dow = int(target_dt.dayofweek)
        default_holiday = 0
        default_workingday = 0 if dow >= 5 else 1
        if target_dt in self.frame.index:
            row_f = self.frame.loc[target_dt]
            if pd.notna(row_f.get("holiday")):
                default_holiday = int(row_f["holiday"])
            if pd.notna(row_f.get("workingday")):
                default_workingday = int(row_f["workingday"])

        holiday = int(payload["holiday"]) if payload.get("holiday") is not None else default_holiday
        workingday = (
            int(payload["workingday"])
            if payload.get("workingday") is not None
            else (0 if holiday == 1 else default_workingday)
        )

        # Apply optional overrides to the last observed hour (t-1) and lags
        if any(
            payload.get(k) is not None
            for k in ("temp_c", "atemp_c", "hum_pct", "windspeed_kmh", "weathersit")
        ):
            last_w = hist_168.iloc[-1]
            cur_phys = normalized_to_physical(
                float(last_w["temp"]),
                float(last_w["atemp"]),
                float(last_w["hum"]),
                float(last_w["windspeed"]),
            )
            temp_c = float(payload.get("temp_c") if payload.get("temp_c") is not None else cur_phys["temp_c"])
            atemp_c = float(payload.get("atemp_c") if payload.get("atemp_c") is not None else cur_phys["atemp_c"])
            hum_pct = float(payload.get("hum_pct") if payload.get("hum_pct") is not None else cur_phys["hum_pct"])
            wind_kmh = float(payload.get("windspeed_kmh") if payload.get("windspeed_kmh") is not None else cur_phys["windspeed_kmh"])
            ws = int(payload.get("weathersit") if payload.get("weathersit") is not None else round(float(last_w["weathersit"])))
            norm = physical_to_normalized(temp_c, atemp_c, hum_pct, wind_kmh)
            last_idx = hist_168.index[-1]
            hist_168.loc[last_idx, "temp"] = norm["temp"]
            hist_168.loc[last_idx, "atemp"] = norm["atemp"]
            hist_168.loc[last_idx, "hum"] = norm["hum"]
            hist_168.loc[last_idx, "windspeed"] = norm["windspeed"]
            hist_168.loc[last_idx, "weathersit"] = float(np.clip(ws, 1, 4))

        if payload.get("cnt_lag_1") is not None:
            hist_168.iloc[-1, hist_168.columns.get_loc("cnt")] = max(float(payload["cnt_lag_1"]), 0.0)
        if payload.get("cnt_lag_24") is not None:
            hist_168.iloc[-24, hist_168.columns.get_loc("cnt")] = max(float(payload["cnt_lag_24"]), 0.0)
        if payload.get("cnt_lag_168") is not None:
            hist_168.iloc[-168, hist_168.columns.get_loc("cnt")] = max(float(payload["cnt_lag_168"]), 0.0)

        X_row, seq_scaled, cal_scaled, naive = self._build_single_step_inputs(
            hist_168, target_dt, holiday, workingday
        )
        predictions = self._predict_all_models_step(X_row, seq_scaled, cal_scaled, naive)

        ml_values = [predictions[m] for m in ("GRU", "XGBoost", "RandomForest", "LSTM", "LinearRegression")]
        consensus_mean = round(float(np.mean(ml_values)), 1)
        consensus_median = round(float(np.median(ml_values)), 1)

        actual_cnt: float | None = None
        if target_dt in self.frame.index and pd.notna(self.frame.loc[target_dt, "cnt"]):
            actual_cnt = float(self.frame.loc[target_dt, "cnt"])

        last_row = hist_168.iloc[-1]
        used_weather = {
            **normalized_to_physical(
                float(last_row["temp"]),
                float(last_row["atemp"]),
                float(last_row["hum"]),
                float(last_row["windspeed"]),
            ),
            "weathersit": int(round(float(last_row["weathersit"]))),
            "weathersit_label": WEATHER_LABELS.get(int(round(float(last_row["weathersit"]))), "Không rõ"),
        }

        history_24h = [
            {
                "datetime": idx.strftime("%Y-%m-%d %H:%M"),
                "cnt": round(float(val), 1),
            }
            for idx, val in hist_168["cnt"].iloc[-24:].items()
        ]

        return {
            "target_datetime": target_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "exact_from_dataset": exact_from_dataset,
            "actual_cnt": actual_cnt,
            "calendar": {
                "hour": int(target_dt.hour),
                "weekday": WEEKDAY_LABELS_VI[dow],
                "holiday": holiday,
                "workingday": workingday,
            },
            "weather_t_minus_1": used_weather,
            "lags_used": {
                "cnt_lag_1": round(float(X_row["cnt_lag_1"].iloc[0]), 1),
                "cnt_lag_24": round(float(X_row["cnt_lag_24"].iloc[0]), 1),
                "cnt_lag_168": round(float(X_row["cnt_lag_168"].iloc[0]), 1),
                "cnt_roll_mean_24": round(float(X_row["cnt_roll_mean_24"].iloc[0]), 1),
            },
            "predictions": predictions,
            "consensus": {
                "mean": consensus_mean,
                "median": consensus_median,
                "min": round(float(min(ml_values)), 1),
                "max": round(float(max(ml_values)), 1),
                "recommended_model": "GRU",
                "recommended_value": predictions["GRU"],
                "best_test_model": "XGBoost",
                "best_test_value": predictions["XGBoost"],
            },
            "operational_guidance": classify_demand_level(consensus_median),
            "history_24h": history_24h,
        }

    def predict_multi_step(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.frame is not None
        start_dt = pd.to_datetime(payload["start_datetime"]).floor("h")
        horizon = int(np.clip(int(payload.get("horizon", 24)), 1, 72))
        selected_models = payload.get("models") or ["GRU", "XGBoost", "RandomForest"]
        selected_models = [
            m for m in selected_models if m in ("GRU", "XGBoost", "RandomForest", "LSTM", "LinearRegression")
        ]
        if not selected_models:
            selected_models = ["GRU", "XGBoost"]

        ref_raw = payload.get("reference_datetime")
        ref_dt = pd.to_datetime(ref_raw).floor("h") if ref_raw else None
        weather_mode = payload.get("weather_mode", "historical")

        base_hist, exact_seed = self._resolve_history_window(start_dt, ref_dt)
        if base_hist["cnt"].isna().any():
            base_hist["cnt"] = base_hist["cnt"].ffill().bfill()
            for col in ("temp", "atemp", "hum", "windspeed", "weathersit"):
                base_hist[col] = base_hist[col].ffill().bfill()

        # Weather preset parameters
        preset_map = {
            "preset_clear": (24.0, 24.0, 52.0, 12.0, 1),
            "preset_hot": (34.0, 38.0, 45.0, 10.0, 1),
            "preset_rain": (16.0, 16.0, 88.0, 24.0, 3),
            "preset_cold": (7.0, 5.0, 65.0, 20.0, 2),
        }

        # Each model maintains its own autoregressive cnt buffer
        buffers: dict[str, pd.DataFrame] = {m: base_hist.copy() for m in selected_models}
        forecast_rows: list[dict[str, Any]] = []

        for step in range(horizon):
            t_dt = start_dt + pd.Timedelta(hours=step)
            prev_dt = t_dt - pd.Timedelta(hours=1)
            dow = int(t_dt.day_of_week)

            # Calendar at t_dt
            holiday = int(payload["holiday"]) if payload.get("holiday") is not None else 0
            if t_dt in self.frame.index and pd.notna(self.frame.loc[t_dt, "holiday"]) and payload.get("holiday") is None:
                holiday = int(self.frame.loc[t_dt, "holiday"])
            workingday = 0 if (dow >= 5 or holiday == 1) else 1
            if t_dt in self.frame.index and pd.notna(self.frame.loc[t_dt, "workingday"]) and payload.get("holiday") is None:
                workingday = int(self.frame.loc[t_dt, "workingday"])

            # Observed weather at t-1 (used for step > 0 when inserting row for prev_dt)
            if step > 0:
                if weather_mode == "historical" and prev_dt in self.frame.index:
                    wf = self.frame.loc[prev_dt]
                    w_vals = {
                        col: float(wf[col]) if pd.notna(wf[col]) else float(base_hist[col].iloc[-1])
                        for col in ("temp", "atemp", "hum", "windspeed", "weathersit")
                    }
                elif weather_mode in preset_map:
                    tc, ac, hp, wk, ws = preset_map[weather_mode]
                    # Subtle realistic diurnal temperature curve (+- 3C)
                    diurnal = 3.0 * np.sin(2 * np.pi * (prev_dt.hour - 9) / 24)
                    norm = physical_to_normalized(tc + diurnal, ac + diurnal, hp, wk)
                    w_vals = {**norm, "weathersit": float(ws)}
                elif weather_mode == "custom":
                    tc = float(payload["temp_c"]) if payload.get("temp_c") is not None else 22.0
                    ac = float(payload["atemp_c"]) if payload.get("atemp_c") is not None else tc
                    hp = float(payload["hum_pct"]) if payload.get("hum_pct") is not None else 60.0
                    wk = float(payload["windspeed_kmh"]) if payload.get("windspeed_kmh") is not None else 12.0
                    ws = int(payload["weathersit"]) if payload.get("weathersit") is not None else 1
                    diurnal = 2.5 * np.sin(2 * np.pi * (prev_dt.hour - 9) / 24)
                    norm = physical_to_normalized(tc + diurnal, ac + diurnal, hp, wk)
                    w_vals = {**norm, "weathersit": float(ws)}
                else:
                    # Cycle weather from base_hist same hour
                    same_hr = base_hist[base_hist.index.hour == prev_dt.hour]
                    ref_w = same_hr.iloc[-1] if not same_hr.empty else base_hist.iloc[-1]
                    w_vals = {
                        col: float(ref_w[col])
                        for col in ("temp", "atemp", "hum", "windspeed", "weathersit")
                    }

                for m in selected_models:
                    for col, val in w_vals.items():
                        buffers[m].loc[prev_dt, col] = val
            else:
                # For step == 0, if custom or preset weather is explicitly requested, override last row (t-1)
                if weather_mode in preset_map or weather_mode == "custom":
                    if weather_mode in preset_map:
                        tc, ac, hp, wk, ws = preset_map[weather_mode]
                    else:
                        tc = float(payload["temp_c"]) if payload.get("temp_c") is not None else 22.0
                        ac = float(payload["atemp_c"]) if payload.get("atemp_c") is not None else tc
                        hp = float(payload["hum_pct"]) if payload.get("hum_pct") is not None else 60.0
                        wk = float(payload["windspeed_kmh"]) if payload.get("windspeed_kmh") is not None else 12.0
                        ws = int(payload["weathersit"]) if payload.get("weathersit") is not None else 1
                    norm = physical_to_normalized(tc, ac, hp, wk)
                    for m in selected_models:
                        last_idx = buffers[m].index[-1]
                        for col, val in norm.items():
                            buffers[m].loc[last_idx, col] = val
                        buffers[m].loc[last_idx, "weathersit"] = float(ws)

            step_entry: dict[str, Any] = {
                "datetime": t_dt.strftime("%Y-%m-%d %H:%M"),
                "hour": int(t_dt.hour),
                "weekday": WEEKDAY_LABELS_VI[dow],
                "actual_cnt": (
                    float(self.frame.loc[t_dt, "cnt"])
                    if (t_dt in self.frame.index and pd.notna(self.frame.loc[t_dt, "cnt"]))
                    else None
                ),
            }

            for m in selected_models:
                buf = buffers[m].iloc[-168:]
                X_row, seq_s, cal_s, naive = self._build_single_step_inputs(
                    buf, t_dt, holiday, workingday
                )
                if m in self.tabular_models:
                    pred = float(max(self.tabular_models[m].predict(X_row)[0], 0.0))
                else:
                    assert self.y_scaler is not None
                    s = self.rnn_models[m].predict([seq_s, cal_s], verbose=0).reshape(-1, 1)
                    pred = float(max(self.y_scaler.inverse_transform(s).ravel()[0], 0.0))
                step_entry[m] = round(pred, 1)

                # Append predicted cnt at t_dt to model's buffer for step + 1
                new_row = buf.iloc[-1:].copy()
                new_row.index = pd.DatetimeIndex([t_dt])
                new_row["cnt"] = pred
                buffers[m] = pd.concat([buf, new_row])

            forecast_rows.append(step_entry)

        # Backtest metrics if actual_cnt is available for all or most steps
        backtest_metrics: dict[str, dict[str, float]] = {}
        valid_gt = [r for r in forecast_rows if r["actual_cnt"] is not None]
        if len(valid_gt) >= 2:
            y_gt = np.array([r["actual_cnt"] for r in valid_gt], dtype=float)
            for m in selected_models:
                y_p = np.array([r[m] for r in valid_gt], dtype=float)
                backtest_metrics[m] = {
                    k: round(v, 3) for k, v in get_metrics(y_gt, y_p).items()
                }

        history_24h = [
            {"datetime": idx.strftime("%Y-%m-%d %H:%M"), "cnt": round(float(val), 1)}
            for idx, val in base_hist["cnt"].iloc[-24:].items()
        ]

        primary_model = selected_models[0]
        peak_row = max(forecast_rows, key=lambda r: r[primary_model])
        total_demand = sum(r[primary_model] for r in forecast_rows)

        return {
            "start_datetime": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "horizon": horizon,
            "models": selected_models,
            "weather_mode": weather_mode,
            "exact_seed": exact_seed,
            "history_24h": history_24h,
            "forecast": forecast_rows,
            "backtest_metrics": backtest_metrics,
            "summary": {
                "primary_model": primary_model,
                "total_predicted_rentals": round(float(total_demand), 0),
                "avg_hourly_rentals": round(float(total_demand / horizon), 1),
                "peak_hour": peak_row["datetime"],
                "peak_demand": peak_row[primary_model],
                "guidance": classify_demand_level(float(peak_row[primary_model])),
            },
        }

    def predict_what_if(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Compare baseline forecast vs a modified weather/calendar scenario."""
        base_req = dict(payload.get("baseline", {}))
        scen_req = dict(payload.get("scenario", {}))
        # Ensure scenario inherits target_datetime and reference_datetime if omitted
        scen_req.setdefault("target_datetime", base_req.get("target_datetime"))
        if "reference_datetime" in base_req and "reference_datetime" not in scen_req:
            scen_req["reference_datetime"] = base_req["reference_datetime"]

        base_res = self.predict_next_hour(base_req)
        scen_res = self.predict_next_hour(scen_req)

        deltas: dict[str, dict[str, float]] = {}
        for m in ALL_MODEL_NAMES:
            b_val = base_res["predictions"][m]
            s_val = scen_res["predictions"][m]
            diff = s_val - b_val
            pct = (diff / b_val * 100.0) if b_val > 0 else 0.0
            deltas[m] = {
                "baseline": b_val,
                "scenario": s_val,
                "diff": round(diff, 1),
                "pct_change": round(pct, 1),
            }

        return {
            "baseline": base_res,
            "scenario": scen_res,
            "comparison": deltas,
        }

    def predict_batch_csv(
        self, csv_text: str, model_name: str = "XGBoost"
    ) -> dict[str, Any]:
        """Run batch prediction on an uploaded CSV matching UCI hour.csv schema.

        - If `cnt` is provided for rows, uses true lagged `cnt` (t-1) and returns evaluation metrics.
        - If `cnt` is absent, seeds initial 168h history from the end of data/hour.csv and
          runs recursive forecasting across all uploaded timestamps.
        """
        assert self.frame is not None and self.y_scaler is not None
        if model_name not in ("GRU", "XGBoost", "RandomForest", "LSTM", "LinearRegression"):
            raise ValueError(f"Mô hình không hợp lệ cho dự báo CSV: {model_name}")

        df = pd.read_csv(io.StringIO(csv_text))
        required = {"dteday", "hr", "temp", "atemp", "hum", "windspeed", "weathersit"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"File CSV thiếu các cột bắt buộc: {sorted(missing)}")

        df["datetime"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
        df = df.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
        has_cnt = "cnt" in df.columns and df["cnt"].notna().all()

        # Seed buffer with last 168 hours from dataset (or before first timestamp if inside dataset)
        first_dt = df["datetime"].iloc[0]
        seed_hist, _ = self._resolve_history_window(first_dt, None)
        if seed_hist["cnt"].isna().any():
            seed_hist["cnt"] = seed_hist["cnt"].ffill().bfill()
            for col in ("temp", "atemp", "hum", "windspeed", "weathersit"):
                seed_hist[col] = seed_hist[col].ffill().bfill()

        buf = seed_hist.copy()
        results: list[dict[str, Any]] = []

        for _, row in df.iterrows():
            t_dt = pd.Timestamp(row["datetime"])
            dow = int(t_dt.dayofweek)
            holiday = int(row["holiday"]) if "holiday" in df.columns and pd.notna(row["holiday"]) else 0
            workingday = (
                int(row["workingday"])
                if "workingday" in df.columns and pd.notna(row["workingday"])
                else (0 if (dow >= 5 or holiday == 1) else 1)
            )

            # Predict t_dt using buf (which ends at t-1)
            X_row, seq_s, cal_s, _ = self._build_single_step_inputs(
                buf.iloc[-168:], t_dt, holiday, workingday
            )
            if model_name in self.tabular_models:
                pred = float(max(self.tabular_models[model_name].predict(X_row)[0], 0.0))
            else:
                s = self.rnn_models[model_name].predict([seq_s, cal_s], verbose=0).reshape(-1, 1)
                pred = float(max(self.y_scaler.inverse_transform(s).ravel()[0], 0.0))

            actual = float(row["cnt"]) if has_cnt else None
            results.append(
                {
                    "datetime": t_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "actual_cnt": round(actual, 1) if actual is not None else None,
                    "predicted_cnt": round(pred, 1),
                    "error": round(pred - actual, 1) if actual is not None else None,
                }
            )

            # Advance buffer with observed weather at t_dt and actual (if available) or predicted cnt
            new_entry = buf.iloc[-1:].copy()
            new_entry.index = pd.DatetimeIndex([t_dt])
            for col in ("temp", "atemp", "hum", "windspeed", "weathersit"):
                new_entry[col] = float(row[col])
            new_entry["cnt"] = actual if actual is not None else pred
            buf = pd.concat([buf.iloc[-167:], new_entry])

        metrics = None
        if has_cnt and len(results) >= 2:
            y_true = np.array([r["actual_cnt"] for r in results], dtype=float)
            y_pred = np.array([r["predicted_cnt"] for r in results], dtype=float)
            metrics = {k: round(v, 3) for k, v in get_metrics(y_true, y_pred).items()}

        return {
            "model": model_name,
            "mode": "backtest_with_actual_cnt" if has_cnt else "recursive_future_forecast",
            "row_count": len(results),
            "metrics": metrics,
            "predictions": results,
        }

    def _resolve_smart_history_window(
        self, start_dt: pd.Timestamp
    ) -> tuple[pd.DataFrame, bool, str]:
        """Resolve a clean 168-hour seed window ending at start_dt - 1h.

        - If start_dt is inside data/hour.csv with sufficient history, returns exact history.
        - For real-time / future dates, searches data/hour.csv (preferring 2012, closest month,
          and exact dayofweek + hour at t-1) so lags and 24h sequence align with the target day.
        """
        assert self.frame is not None
        frame = self.frame
        prev_dt = start_dt - pd.Timedelta(hours=1)

        if (
            prev_dt in frame.index
            and (start_dt - pd.Timedelta(hours=168)) in frame.index
        ):
            hist = frame.loc[start_dt - pd.Timedelta(hours=168) : prev_dt].copy()
            if len(hist) == 168 and hist["cnt"].notna().sum() >= 140:
                if hist["cnt"].isna().any():
                    hist["cnt"] = hist["cnt"].ffill().bfill()
                    for col in ("temp", "atemp", "hum", "windspeed", "weathersit"):
                        hist[col] = hist[col].ffill().bfill()
                return hist, True, f"Lịch sử thực tế UCI đến {prev_dt.strftime('%Y-%m-%d %H:%M')}"

        # Smart pattern matching for future dates
        target_dow = int(prev_dt.day_of_week)
        target_hr = int(prev_dt.hour)
        target_month = int(prev_dt.month)

        candidates = frame.index[
            (frame.index.day_of_week == target_dow) & (frame.index.hour == target_hr)
        ]
        best_slice: pd.DataFrame | None = None
        best_score = -10**9
        best_end_ts: pd.Timestamp | None = None

        min_ts = frame.index.min() + pd.Timedelta(hours=167)
        for end_ts in candidates:
            if end_ts < min_ts:
                continue
            sl = frame.loc[end_ts - pd.Timedelta(hours=167) : end_ts]
            if len(sl) != 168:
                continue
            missing_cnt = int(sl["cnt"].isna().sum())
            if missing_cnt > 12:
                continue
            # Circular month distance (Dec <-> Jan = 1)
            m_diff = abs(int(end_ts.month) - target_month)
            m_dist = min(m_diff, 12 - m_diff)
            year_bonus = 20 if end_ts.year == 2012 else 0
            score = year_bonus - m_dist * 3 - missing_cnt * 5
            if score > best_score:
                best_score = score
                best_slice = sl
                best_end_ts = end_ts

        if best_slice is None or best_end_ts is None:
            hist, exact = self._resolve_history_window(start_dt, None)
            return hist, exact, "Chuỗi cuối tập dữ liệu UCI"

        hist = best_slice.copy()
        for col in ("cnt", "temp", "atemp", "hum", "windspeed", "weathersit"):
            hist[col] = pd.to_numeric(hist[col], errors="coerce").ffill().bfill()

        hist.index = pd.date_range(end=prev_dt, periods=168, freq="h")
        hist.index.name = "datetime"
        anchor_desc = (
            f"Neo chu kỳ tương đồng: 168h đến {best_end_ts.strftime('%Y-%m-%d %H:%M')} "
            f"(cùng {WEEKDAY_LABELS_VI[target_dow]} {target_hr:02d}h)"
        )
        return hist, False, anchor_desc

    def predict_realtime(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Real-time multi-hour forecasting anchored to the chosen date & click timestamp."""
        assert self.frame is not None and self.y_scaler is not None

        start_date = str(payload["start_date"]).strip()
        clicked_time_raw = str(payload.get("clicked_time") or "").strip()
        now_ts = pd.Timestamp.now()

        if clicked_time_raw:
            parts = clicked_time_raw.split(":")
            c_hour = int(parts[0])
            c_min = int(parts[1]) if len(parts) > 1 else 0
            c_sec = int(parts[2]) if len(parts) > 2 else 0
            clicked_time_str = f"{c_hour:02d}:{c_min:02d}:{c_sec:02d}"
        else:
            c_hour = int(now_ts.hour)
            clicked_time_str = now_ts.strftime("%H:%M:%S")

        if payload.get("start_hour") is not None:
            anchor_hour = int(np.clip(int(payload["start_hour"]), 0, 23))
        else:
            anchor_hour = c_hour

        start_dt = pd.to_datetime(f"{start_date} {anchor_hour:02d}:00:00")
        horizon = int(np.clip(int(payload.get("horizon", 24)), 1, 168))
        fleet_scale = float(np.clip(float(payload.get("fleet_scale") or 1.0), 0.1, 10.0))

        primary_model = str(payload.get("primary_model") or "Ensemble")
        if primary_model not in ("Ensemble", "GRU", "XGBoost", "RandomForest", "LSTM", "LinearRegression"):
            primary_model = "Ensemble"

        requested_compare = payload.get("compare_models") or ["Ensemble", "XGBoost", "GRU", "RandomForest"]
        display_models: list[str] = []
        for m in [primary_model, *requested_compare]:
            if m in ("Ensemble", "GRU", "XGBoost", "RandomForest", "LSTM", "LinearRegression") and m not in display_models:
                display_models.append(m)

        # Constituent models needed to run
        run_models: list[str] = []
        for m in display_models:
            if m == "Ensemble":
                for sub in ENSEMBLE_WEIGHTS:
                    if sub not in run_models:
                        run_models.append(sub)
            elif m not in run_models:
                run_models.append(m)

        base_hist, exact_seed, anchor_info = self._resolve_smart_history_window(start_dt)

        # Resolve hourly weather across [start_dt - 1h, start_dt + horizon - 1h]
        weather_source = str(payload.get("weather_source") or "default").lower()
        city = str(payload.get("city") or "Hanoi").strip()
        owm_key = payload.get("owm_api_key")
        weather_grid_idx = pd.date_range(
            start=start_dt - pd.Timedelta(hours=1), periods=horizon + 1, freq="h"
        )

        weather_by_dt: dict[pd.Timestamp, dict[str, Any]] = {}
        weather_meta = {"source": "default", "location": "Mặc định lịch sử UCI (theo tháng & giờ)", "fallback_note": None}

        if payload.get("hourly_weather"):
            for item in payload["hourly_weather"]:
                ts = pd.to_datetime(item["datetime"]).floor("h")
                weather_by_dt[ts] = item
            weather_meta = {
                "source": weather_source,
                "location": payload.get("weather_location") or city,
                "fallback_note": None,
            }
        elif weather_source == "openweathermap":
            owm_res = fetch_openweathermap_hourly(city, owm_key, start_dt, horizon)
            for item in owm_res["hourly"]:
                weather_by_dt[pd.to_datetime(item["datetime"]).floor("h")] = item
            weather_meta = {
                "source": "openweathermap",
                "location": owm_res["location"],
                "fallback_note": None,
            }
        elif weather_source == "openmeteo":
            om_res = fetch_openmeteo_hourly(city, start_dt, horizon)
            for item in om_res["hourly"]:
                weather_by_dt[pd.to_datetime(item["datetime"]).floor("h")] = item
            weather_meta = {
                "source": "openmeteo",
                "location": om_res["location"],
                "fallback_note": None,
            }

        # Build complete weather lookup with historical (if inside dataset) or climatology default fallback
        resolved_weather: dict[pd.Timestamp, dict[str, Any]] = {}
        has_user_temp = payload.get("temp_c") is not None
        has_user_atemp = payload.get("atemp_c") is not None
        has_user_hum = payload.get("hum_pct") is not None
        has_user_wind = payload.get("windspeed_kmh") is not None
        has_user_ws = payload.get("weathersit") is not None

        for ts in weather_grid_idx:
            if ts in weather_by_dt:
                base_w = dict(weather_by_dt[ts])
            elif exact_seed and weather_source in ("default", "historical") and ts in self.frame.index:
                wf = self.frame.loc[ts]
                if pd.notna(wf["temp"]):
                    phys = normalized_to_physical(
                        float(wf["temp"]), float(wf["atemp"]), float(wf["hum"]), float(wf["windspeed"])
                    )
                    ws_val = int(round(float(wf["weathersit"])))
                    base_w = {
                        **phys,
                        "weathersit": ws_val,
                        "description": f"{WEATHER_LABELS.get(ws_val, '')} (Thực tế lịch sử)",
                        "source": "historical",
                    }
                    weather_meta = {"source": "historical", "location": "Dữ liệu thực tế UCI", "fallback_note": None}
                else:
                    base_w = dict(self.climatology_table[(int(ts.month), int(ts.hour))])
            else:
                base_w = dict(self.climatology_table[(int(ts.month), int(ts.hour))])

            # Apply optional user attribute overrides (leaving blank = keep OWM / climatology default)
            if has_user_temp:
                t_user = float(payload["temp_c"])
                # Preserve exact user temp at step 0 (start_dt - 1h), subtle diurnal curve afterward
                diurnal_offset = 2.0 * (
                    np.sin(2 * np.pi * (ts.hour - 9) / 24)
                    - np.sin(2 * np.pi * ((start_dt - pd.Timedelta(hours=1)).hour - 9) / 24)
                )
                base_w["temp_c"] = round(float(np.clip(t_user + diurnal_offset, -10.0, 45.0)), 1)
                if not has_user_atemp:
                    base_w["atemp_c"] = base_w["temp_c"]
            if has_user_atemp:
                a_user = float(payload["atemp_c"])
                diurnal_offset = 2.0 * (
                    np.sin(2 * np.pi * (ts.hour - 9) / 24)
                    - np.sin(2 * np.pi * ((start_dt - pd.Timedelta(hours=1)).hour - 9) / 24)
                )
                base_w["atemp_c"] = round(float(np.clip(a_user + diurnal_offset, -15.0, 50.0)), 1)
            if has_user_hum:
                base_w["hum_pct"] = round(float(np.clip(float(payload["hum_pct"]), 0.0, 100.0)), 0)
            if has_user_wind:
                base_w["windspeed_kmh"] = round(float(np.clip(float(payload["windspeed_kmh"]), 0.0, 100.0)), 1)
            if has_user_ws:
                ws_override = int(np.clip(int(payload["weathersit"]), 1, 4))
                base_w["weathersit"] = ws_override
                base_w["description"] = WEATHER_LABELS.get(ws_override, "")

            resolved_weather[ts] = base_w

        # Autoregressive buffers per constituent model
        buffers: dict[str, pd.DataFrame] = {m: base_hist.copy() for m in run_models}
        hourly_results: list[dict[str, Any]] = []

        for step in range(horizon):
            t_dt = start_dt + pd.Timedelta(hours=step)
            prev_dt = t_dt - pd.Timedelta(hours=1)
            dow = int(t_dt.day_of_week)

            # Calendar at t_dt
            user_hol = payload.get("holiday")
            user_work = payload.get("workingday")
            if user_hol is not None:
                holiday = int(user_hol)
            elif t_dt in self.frame.index and pd.notna(self.frame.loc[t_dt, "holiday"]):
                holiday = int(self.frame.loc[t_dt, "holiday"])
            else:
                holiday = 0

            if user_work is not None:
                workingday = int(user_work)
            elif user_hol is not None:
                workingday = 0 if (dow >= 5 or holiday == 1) else 1
            elif t_dt in self.frame.index and pd.notna(self.frame.loc[t_dt, "workingday"]):
                workingday = int(self.frame.loc[t_dt, "workingday"])
            else:
                workingday = 0 if (dow >= 5 or holiday == 1) else 1

            # Update weather at prev_dt in every buffer
            w_prev = resolved_weather[prev_dt]
            w_norm = physical_to_normalized(
                w_prev["temp_c"], w_prev["atemp_c"], w_prev["hum_pct"], w_prev["windspeed_kmh"]
            )
            w_vals = {**w_norm, "weathersit": float(w_prev["weathersit"])}
            for m in run_models:
                target_idx = buffers[m].index[-1] if step == 0 else prev_dt
                for col, val in w_vals.items():
                    buffers[m].loc[target_idx, col] = val

            raw_preds: dict[str, float] = {}
            for m in run_models:
                buf = buffers[m].iloc[-168:]
                X_row, seq_s, cal_s, _ = self._build_single_step_inputs(
                    buf, t_dt, holiday, workingday
                )
                if m in self.tabular_models:
                    pred = float(max(self.tabular_models[m].predict(X_row)[0], 0.0))
                else:
                    s = self.rnn_models[m].predict([seq_s, cal_s], verbose=0).reshape(-1, 1)
                    pred = float(max(self.y_scaler.inverse_transform(s).ravel()[0], 0.0))
                raw_preds[m] = pred

                # Advance autoregressive buffer with unscaled prediction
                new_row = buf.iloc[-1:].copy()
                new_row.index = pd.DatetimeIndex([t_dt])
                new_row["cnt"] = pred
                buffers[m] = pd.concat([buf, new_row])

            if "Ensemble" in display_models or primary_model == "Ensemble":
                raw_preds["Ensemble"] = sum(
                    w * raw_preds[sub] for sub, w in ENSEMBLE_WEIGHTS.items()
                )

            scaled_preds = {
                m: round(raw_preds[m] * fleet_scale, 1) for m in display_models
            }
            primary_val = scaled_preds[primary_model]

            sigma = (
                self.hourly_residual_std.get(primary_model, {}).get(int(t_dt.hour), 40.0)
                * np.sqrt(1.0 + 0.015 * step)
                * fleet_scale
            )
            ci_low = round(max(0.0, primary_val - 1.28 * sigma), 1)
            ci_high = round(primary_val + 1.28 * sigma, 1)

            hist_base = round(
                self.baseline_table.get((int(t_dt.month), int(dow >= 5), int(t_dt.hour)), 190.0)
                * fleet_scale,
                1,
            )

            actual_val: float | None = None
            if t_dt in self.frame.index and pd.notna(self.frame.loc[t_dt, "cnt"]):
                actual_val = round(float(self.frame.loc[t_dt, "cnt"]) * fleet_scale, 1)

            guidance = classify_demand_level(primary_val / fleet_scale)

            # Display weather associated with target hour (fallback to w_prev if final edge)
            w_disp = resolved_weather.get(t_dt, w_prev)
            hourly_results.append(
                {
                    "step": step + 1,
                    "datetime": t_dt.strftime("%Y-%m-%d %H:%M"),
                    "date_label": t_dt.strftime("%d/%m"),
                    "time_label": t_dt.strftime("%H:%M"),
                    "hour": int(t_dt.hour),
                    "weekday": WEEKDAY_LABELS_VI[dow],
                    "temp_c": w_disp["temp_c"],
                    "atemp_c": w_disp["atemp_c"],
                    "hum_pct": w_disp["hum_pct"],
                    "windspeed_kmh": w_disp["windspeed_kmh"],
                    "weathersit": int(w_disp["weathersit"]),
                    "weathersit_label": WEATHER_LABELS.get(int(w_disp["weathersit"]), ""),
                    "weather_desc": w_disp.get("description", ""),
                    "primary_pred": primary_val,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "historical_baseline": hist_base,
                    "actual_cnt": actual_val,
                    "predictions": scaled_preds,
                    "level": guidance["level"],
                    "badge": guidance["badge"],
                    "advice": guidance["advice"],
                }
            )

        # Backtest metrics if ground truth exists
        backtest_metrics: dict[str, dict[str, float]] = {}
        valid_gt = [r for r in hourly_results if r["actual_cnt"] is not None]
        if len(valid_gt) >= 2:
            y_gt = np.array([r["actual_cnt"] for r in valid_gt], dtype=float)
            for m in display_models:
                y_p = np.array([r["predictions"][m] for r in valid_gt], dtype=float)
                backtest_metrics[m] = {k: round(v, 3) for k, v in get_metrics(y_gt, y_p).items()}

        total_pred = sum(r["primary_pred"] for r in hourly_results)
        total_base = sum(r["historical_baseline"] for r in hourly_results)
        diff_vs_base_pct = round(
            ((total_pred - total_base) / total_base * 100.0) if total_base > 0 else 0.0, 1
        )
        peak_row = max(hourly_results, key=lambda r: r["primary_pred"])
        trough_row = min(hourly_results, key=lambda r: r["primary_pred"])

        return {
            "clicked_timestamp": f"{start_date} {clicked_time_str}",
            "clicked_time": clicked_time_str,
            "forecast_start": start_dt.strftime("%Y-%m-%d %H:%M"),
            "forecast_end": (start_dt + pd.Timedelta(hours=horizon - 1)).strftime("%Y-%m-%d %H:%M"),
            "horizon": horizon,
            "primary_model": primary_model,
            "compare_models": display_models,
            "fleet_scale": fleet_scale,
            "exact_seed": exact_seed,
            "anchor_info": anchor_info,
            "weather_meta": weather_meta,
            "summary": {
                "total_predicted": round(total_pred, 0),
                "avg_hourly": round(total_pred / horizon, 1),
                "historical_total": round(total_base, 0),
                "diff_vs_baseline_pct": diff_vs_base_pct,
                "peak_datetime": peak_row["datetime"],
                "peak_value": peak_row["primary_pred"],
                "peak_level": peak_row["level"],
                "peak_badge": peak_row["badge"],
                "peak_advice": peak_row["advice"],
                "trough_datetime": trough_row["datetime"],
                "trough_value": trough_row["primary_pred"],
            },
            "backtest_metrics": backtest_metrics,
            "hourly": hourly_results,
        }

    def retrain_tabular(self) -> dict[str, Any]:
        """Fast retrain of tabular models & refresh reports (keeps existing RNNs)."""
        self.initialize(force_retrain_tabular=True)
        return self.get_overview()


engine = ForecastEngine()
