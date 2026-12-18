"""FastAPI localhost server for the Bike Sharing Demand Forecasting application.

Run with:
    python app.py
or:
    uvicorn app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import os
import socket
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from forecast_engine import DATA_PATH, OUTPUT_DIR, engine
from weather_service import fetch_openmeteo_hourly, fetch_openweathermap_hourly

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
WEB_DIR.mkdir(exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine.initialize()
    yield


app = FastAPI(
    title="Bike Sharing Demand Forecasting",
    description="Dự báo nhu cầu thuê xe đạp theo thời gian thực trên UCI Bike Sharing Dataset",
    version="1.0.0",
    lifespan=lifespan,
)

if OUTPUT_DIR.exists():
    app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


# ------------------------------------------------------------------
# Request Schemas
# ------------------------------------------------------------------


class NextHourRequest(BaseModel):
    target_datetime: str = Field(..., description="YYYY-MM-DD HH:MM:SS")
    reference_datetime: str | None = Field(
        None, description="Optional historical anchor timestamp in hour.csv"
    )
    temp_c: float | None = Field(None, ge=-10, le=50)
    atemp_c: float | None = Field(None, ge=-15, le=55)
    hum_pct: float | None = Field(None, ge=0, le=100)
    windspeed_kmh: float | None = Field(None, ge=0, le=100)
    weathersit: int | None = Field(None, ge=1, le=4)
    holiday: int | None = Field(None, ge=0, le=1)
    workingday: int | None = Field(None, ge=0, le=1)
    cnt_lag_1: float | None = Field(None, ge=0)
    cnt_lag_24: float | None = Field(None, ge=0)
    cnt_lag_168: float | None = Field(None, ge=0)


class MultiStepRequest(BaseModel):
    start_datetime: str = Field(..., description="First forecast hour YYYY-MM-DD HH:MM:SS")
    horizon: int = Field(24, ge=1, le=72)
    models: list[str] = Field(default_factory=lambda: ["GRU", "XGBoost", "RandomForest"])
    reference_datetime: str | None = None
    weather_mode: str = Field(
        "historical",
        description="historical | preset_clear | preset_hot | preset_rain | preset_cold | custom",
    )
    temp_c: float | None = Field(22.0, ge=-10, le=50)
    atemp_c: float | None = Field(22.0, ge=-15, le=55)
    hum_pct: float | None = Field(60.0, ge=0, le=100)
    windspeed_kmh: float | None = Field(12.0, ge=0, le=100)
    weathersit: int | None = Field(1, ge=1, le=4)
    holiday: int | None = Field(None, ge=0, le=1)


class WhatIfRequest(BaseModel):
    baseline: dict[str, Any]
    scenario: dict[str, Any]


class BatchCsvRequest(BaseModel):
    csv_text: str = Field(..., min_length=10)
    model: str = Field("XGBoost")


class WeatherPreviewRequest(BaseModel):
    source: str = Field("openweathermap", description="openweathermap | openmeteo")
    city: str = Field("Hanoi")
    owm_api_key: str | None = None
    start_date: str = Field(...)
    start_hour: int = Field(0, ge=0, le=23)
    horizon: int = Field(24, ge=1, le=168)


class RealtimeForecastRequest(BaseModel):
    start_date: str = Field(..., description="YYYY-MM-DD")
    clicked_time: str | None = Field(None, description="HH:MM:SS lúc người dùng bấm Dự đoán")
    start_hour: int | None = Field(None, ge=0, le=23)
    horizon: int = Field(24, ge=1, le=168)
    primary_model: str = Field("Ensemble")
    compare_models: list[str] = Field(
        default_factory=lambda: ["Ensemble", "XGBoost", "GRU", "RandomForest"]
    )
    weather_source: str = Field(
        "default",
        description="default | openweathermap | openmeteo | manual | historical",
    )
    city: str = Field("Hanoi")
    owm_api_key: str | None = None
    weather_location: str | None = None
    hourly_weather: list[dict[str, Any]] | None = None
    temp_c: float | None = Field(None, ge=-15, le=50)
    atemp_c: float | None = Field(None, ge=-20, le=55)
    hum_pct: float | None = Field(None, ge=0, le=100)
    windspeed_kmh: float | None = Field(None, ge=0, le=120)
    weathersit: int | None = Field(None, ge=1, le=4)
    holiday: int | None = Field(None, ge=0, le=1)
    workingday: int | None = Field(None, ge=0, le=1)
    fleet_scale: float = Field(1.0, ge=0.1, le=10.0)


# ------------------------------------------------------------------
# Routes
# ------------------------------------------------------------------


@app.get("/", include_in_schema=False)
def serve_index():
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        return PlainTextResponse("Frontend chưa được tạo tại web/index.html", status_code=404)
    return FileResponse(str(index_path))


@app.get("/api/health")
def health():
    return {"status": "ok", "ready": engine.ready}


@app.get("/api/overview")
def api_overview():
    try:
        return engine.get_overview()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/models/comparison")
def api_model_comparison():
    try:
        return engine.get_model_comparison()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/models/test-series")
def api_test_series(
    start: str | None = Query(None),
    end: str | None = Query(None),
    limit: int = Query(168, ge=0, le=2000),
):
    try:
        return engine.get_test_series(start=start, end=end, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models/residuals")
def api_residuals(model: str = Query("XGBoost")):
    try:
        return engine.get_residuals(model_name=model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/eda")
def api_eda(
    year: str = Query("all"),
    season: str = Query("all"),
    workingday: str = Query("all"),
):
    try:
        return engine.get_eda_analytics(year=year, season=season, workingday=workingday)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/predict/next-hour")
def api_predict_next_hour(req: NextHourRequest):
    try:
        return engine.predict_next_hour(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/predict/multi-step")
def api_predict_multi_step(req: MultiStepRequest):
    try:
        return engine.predict_multi_step(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/predict/what-if")
def api_predict_what_if(req: WhatIfRequest):
    try:
        return engine.predict_what_if(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/predict/batch-csv")
def api_predict_batch_csv(req: BatchCsvRequest):
    try:
        return engine.predict_batch_csv(req.csv_text, model_name=req.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/weather/preview")
def api_weather_preview(req: WeatherPreviewRequest):
    try:
        start_dt = pd.to_datetime(f"{req.start_date} {req.start_hour:02d}:00:00")
        if req.source == "openweathermap":
            return fetch_openweathermap_hourly(req.city, req.owm_api_key, start_dt, req.horizon)
        if req.source == "openmeteo":
            return fetch_openmeteo_hourly(req.city, start_dt, req.horizon)
        raise ValueError("Nguồn thời tiết phải là 'openweathermap' hoặc 'openmeteo'.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/predict/realtime")
def api_predict_realtime(req: RealtimeForecastRequest):
    try:
        return engine.predict_realtime(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/sample-batch-csv")
def api_sample_batch_csv(include_cnt: bool = Query(True)):
    if not DATA_PATH.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy data/hour.csv")
    df = pd.read_csv(DATA_PATH).tail(48).copy()
    cols = ["dteday", "hr", "holiday", "workingday", "weathersit", "temp", "atemp", "hum", "windspeed"]
    if include_cnt:
        cols.append("cnt")
    csv_out = df[cols].to_csv(index=False)
    return PlainTextResponse(
        content=csv_out,
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="sample_bike_48h{"_eval" if include_cnt else ""}.csv"'
        },
    )


@app.get("/api/export/test-predictions")
def api_export_test_predictions():
    path = OUTPUT_DIR / "test_predictions.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Chưa có file test_predictions.csv")
    return FileResponse(str(path), media_type="text/csv", filename="test_predictions.csv")


@app.post("/api/retrain-fast")
def api_retrain_fast():
    try:
        overview = engine.retrain_tabular()
        return {"status": "retrained_tabular", "overview": overview}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.3)
        if probe.connect_ex((host, port)) == 0:
            return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def _pick_available_port(host: str, preferred_port: int, max_tries: int = 20) -> int:
    for offset in range(max_tries):
        candidate = preferred_port + offset
        if _is_port_free(host, candidate):
            return candidate
    raise RuntimeError(
        f"Không tìm thấy cổng trống từ {preferred_port} đến {preferred_port + max_tries - 1}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BikeFlow AI Localhost Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args = parser.parse_args()

    chosen_port = _pick_available_port(args.host, args.port)
    if chosen_port != args.port:
        print(
            f"[Thong bao] Cong {args.port} dang duoc su dung, tu dong chuyen sang cong {chosen_port}."
        )
    print(f"=== BikeFlow AI dang khoi chay tai: http://{args.host}:{chosen_port} ===")
    uvicorn.run("app:app", host=args.host, port=chosen_port, reload=False)

