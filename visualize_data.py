
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================================
# 1. KHAI BÁO ĐƯỜNG DẪN VÀ CẤU HÌNH
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "hour.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Cấu hình hiển thị biểu đồ
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.figsize"] = (11, 6)
plt.rcParams["figure.dpi"] = 120


# ==========================================================
# 2. HÀM LƯU BIỂU ĐỒ
# ==========================================================

def save_plot(fig, filename):
    """Lưu biểu đồ thành file PNG và đóng hình."""
    save_path = OUTPUT_DIR / filename

    fig.tight_layout()
    fig.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Da luu: {save_path}")


# ==========================================================
# 3. ĐỌC VÀ KIỂM TRA DỮ LIỆU
# ==========================================================

print("=" * 60)
print("BAT DAU PHAN TICH DU LIEU BIKE SHARING")
print("=" * 60)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Khong tim thay file du lieu: {DATA_PATH}\n"
        "Hay kiem tra file hour.csv trong thu muc data."
    )

df = pd.read_csv(DATA_PATH)

required_columns = [
    "dteday", "hr", "cnt", "temp",
    "hum", "windspeed", "weathersit",
    "workingday", "weekday", "mnth"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Thieu cac cot du lieu: {missing_columns}"
    )

# Chuyển đổi dữ liệu ngày và giờ
df["dteday"] = pd.to_datetime(
    df["dteday"],
    errors="coerce"
)

df["hr"] = pd.to_numeric(
    df["hr"],
    errors="coerce"
)

df["cnt"] = pd.to_numeric(
    df["cnt"],
    errors="coerce"
)

# Tạo cột thời gian hoàn chỉnh
df["datetime"] = (
    df["dteday"]
    + pd.to_timedelta(df["hr"], unit="h")
)

# Loại bỏ các bản ghi không có thời gian hoặc biến mục tiêu
df = df.dropna(subset=["datetime", "cnt"]).copy()

# Sắp xếp theo thời gian
df = (
    df.sort_values("datetime")
    .drop_duplicates(subset=["datetime"])
    .reset_index(drop=True)
)

# Tạo đặc trưng lịch từ ngày thực tế
df["month"] = df["datetime"].dt.month
df["day_of_week"] = df["datetime"].dt.dayofweek

# Tên thứ bằng tiếng Việt
weekday_mapping = {
    0: "Thứ Hai",
    1: "Thứ Ba",
    2: "Thứ Tư",
    3: "Thứ Năm",
    4: "Thứ Sáu",
    5: "Thứ Bảy",
    6: "Chủ Nhật"
}

weekday_order = [
    "Thứ Hai", "Thứ Ba", "Thứ Tư",
    "Thứ Năm", "Thứ Sáu", "Thứ Bảy",
    "Chủ Nhật"
]

df["weekday_name"] = (
    df["day_of_week"].map(weekday_mapping)
)

print("\nThong tin du lieu:")
print("So ban ghi:", len(df))
print("So thuoc tinh:", len(df.columns))
print("Thoi gian bat dau:", df["datetime"].min())
print("Thoi gian ket thuc:", df["datetime"].max())
print("So gia tri thieu:\n", df.isnull().sum())

print("\nThong ke bien cnt:")
print(df["cnt"].describe())


# ==========================================================
# 4. BIỂU ĐỒ 1: HISTOGRAM - PHÂN BỐ CNT
# ==========================================================

fig, ax = plt.subplots()

ax.hist(
    df["cnt"],
    bins=40,
    edgecolor="black",
    alpha=0.8
)

ax.set_title(
    "Phân bố số lượt thuê xe theo giờ",
    fontsize=15
)
ax.set_xlabel("Số lượt thuê xe (cnt)")
ax.set_ylabel("Tần suất")
ax.grid(axis="y", alpha=0.3)

save_plot(fig, "01_histogram_cnt.png")


# ==========================================================
# 5. BIỂU ĐỒ 2: BOXPLOT - PHÂN TÁN CNT
# ==========================================================

fig, ax = plt.subplots()

ax.boxplot(
    df["cnt"],
    vert=True,
    patch_artist=True
)

ax.set_title(
    "Boxplot phân bố số lượt thuê xe",
    fontsize=15
)
ax.set_ylabel("Số lượt thuê xe (cnt)")
ax.set_xticklabels(["cnt"])
ax.grid(axis="y", alpha=0.3)

save_plot(fig, "02_boxplot_cnt.png")


# ==========================================================
# 6. BIỂU ĐỒ 3: NHU CẦU THEO GIỜ TRONG NGÀY
# ==========================================================

hour_avg = (
    df.groupby("hr")["cnt"]
    .mean()
    .reindex(range(24))
)

fig, ax = plt.subplots()

ax.plot(
    hour_avg.index,
    hour_avg.values,
    marker="o",
    linewidth=2
)

ax.set_title(
    "Số lượt thuê xe trung binh theo giờ",
    fontsize=15
)
ax.set_xlabel("Giờ trong ngày")
ax.set_ylabel("Số lượt thuê xe trung bình")
ax.set_xticks(range(24))
ax.grid(alpha=0.3)

save_plot(fig, "03_demand_by_hour.png")


# ==========================================================
# 7. BIỂU ĐỒ 4: NHU CẦU THEO NGÀY TRONG TUẦN
# ==========================================================

weekday_avg = (
    df.groupby("weekday_name")["cnt"]
    .mean()
    .reindex(weekday_order)
)

fig, ax = plt.subplots()

ax.bar(
    weekday_avg.index,
    weekday_avg.values,
    edgecolor="black"
)

ax.set_title(
    "Số lượt thuê xe trung bình theo ngày trong tuần",
    fontsize=15
)
ax.set_xlabel("Ngày trong tuần")
ax.set_ylabel("Số lượt thuê xe trung bình")
ax.tick_params(axis="x", rotation=20)
ax.grid(axis="y", alpha=0.3)

save_plot(fig, "04_demand_by_weekday.png")


# ==========================================================
# 8. BIỂU ĐỒ 5: NHU CẦU THEO THÁNG
# ==========================================================

month_avg = (
    df.groupby("month")["cnt"]
    .mean()
    .reindex(range(1, 13))
)

fig, ax = plt.subplots()

ax.plot(
    month_avg.index,
    month_avg.values,
    marker="o",
    linewidth=2
)

ax.set_title(
    "Số lượt thuê xe trung bình theo tháng",
    fontsize=15
)
ax.set_xlabel("Tháng")
ax.set_ylabel("Số lượt thuê xe trung bình")
ax.set_xticks(range(1, 13))
ax.grid(alpha=0.3)

save_plot(fig, "05_demand_by_month.png")


# ==========================================================
# 9. BIỂU ĐỒ 6: NHU CẦU THEO MÃ MÙA
# ==========================================================

if "season" in df.columns:

    season_avg = (
        df.groupby("season")["cnt"]
        .mean()
        .reindex([1, 2, 3, 4])
    )

    fig, ax = plt.subplots()

    ax.bar(
        ["Mùa xuân", "Mùa hạ", "Mùa thu", "Mùa đông"],
        season_avg.values,
        edgecolor="black"
    )

    ax.set_title(
        "Số lượt thuê xe trung bình theo mùa",
        fontsize=15
    )
    ax.set_xlabel("Mã mùa")
    ax.set_ylabel("Số lượt thuê xe trung bình")
    ax.grid(axis="y", alpha=0.3)

    save_plot(fig, "06_demand_by_season.png")


# ==========================================================
# 10. BIỂU ĐỒ 7: NGÀY LÀM VIỆC VÀ NGÀY KHÔNG LÀM VIỆC
# ==========================================================

working_avg = (
    df.groupby("workingday")["cnt"]
    .mean()
    .reindex([0, 1])
)

fig, ax = plt.subplots()

ax.bar(
    ["Ngày nghỉ", "Ngày làm việc"],
    working_avg.values,
    edgecolor="black"
)

ax.set_title(
    "So sánh nhu cầu thuê xe theo ngày làm việc",
    fontsize=15
)
ax.set_ylabel("Số lượt thuê xe trung bình")
ax.grid(axis="y", alpha=0.3)

save_plot(fig, "07_workingday_comparison.png")


# ==========================================================
# 11. BIỂU ĐỒ 8: HEATMAP GIỜ VÀ NGÀY TRONG TUẦN
# ==========================================================

heatmap_data = df.pivot_table(
    index="weekday_name",
    columns="hr",
    values="cnt",
    aggfunc="mean"
)

heatmap_data = heatmap_data.reindex(weekday_order)

fig, ax = plt.subplots(figsize=(14, 6))

im = ax.imshow(
    heatmap_data.values,
    aspect="auto",
    cmap="YlOrRd"
)

ax.set_title(
    "Heatmap nhu cầu thuê xe theo giờ và ngày trong tuần",
    fontsize=15
)

ax.set_xlabel("Giờ trong ngày")
ax.set_ylabel("Ngày trong tuần")

ax.set_xticks(range(24))
ax.set_xticklabels(range(24))
ax.set_yticks(range(7))
ax.set_yticklabels(weekday_order)

fig.colorbar(
    im,
    ax=ax,
    label="Số lượt thuê xe trung bình"
)

save_plot(fig, "08_heatmap_hour_weekday.png")


# ==========================================================
# 12. BIỂU ĐỒ 9: NHIỆT ĐỘ VÀ SỐ LƯỢT THUÊ XE
# ==========================================================

fig, ax = plt.subplots()

ax.scatter(
    df["temp"],
    df["cnt"],
    alpha=0.25,
    s=10
)

ax.set_title(
    "Mối quan hệ giữa nhiệt độ và số lượt thuê xe",
    fontsize=15
)
ax.set_xlabel("Nhiệt độ (Giá trị đã chuẩn hóa)")
ax.set_ylabel("Số lượt thuê xe (cnt)")
ax.grid(alpha=0.3)

save_plot(fig, "09_temp_vs_cnt.png")


# ==========================================================
# 13. BIỂU ĐỒ 10: ĐỘ ẨM VÀ SỐ LƯỢT THUÊ XE
# ==========================================================

fig, ax = plt.subplots()

ax.scatter(
    df["hum"],
    df["cnt"],
    alpha=0.25,
    s=10
)

ax.set_title(
    "MMối quan hệ giữa độ ẩm và số lượt thuê xe",
    fontsize=15
)
ax.set_xlabel("Độ ẩm (giá trị đã chuẩn hóa)")
ax.set_ylabel("Số lượt thuê xe (cnt)")
ax.grid(alpha=0.3)

save_plot(fig, "10_humidity_vs_cnt.png")


# ==========================================================
# 14. BIỂU ĐỒ 11: TỐC ĐỘ GIÓ VÀ SỐ LƯỢT THUÊ XE
# ==========================================================

fig, ax = plt.subplots()

ax.scatter(
    df["windspeed"],
    df["cnt"],
    alpha=0.25,
    s=10
)

ax.set_title(
    "Mối quan hệ giữa tốc độ gió và số lượt thuê xe",
    fontsize=15
)
ax.set_xlabel("Tốc độ gió (giá trị đã chuẩn hóa)")
ax.set_ylabel("Số lượt thuê xe (cnt)")
ax.grid(alpha=0.3)

save_plot(fig, "11_windspeed_vs_cnt.png")


# ==========================================================
# 15. BIỂU ĐỒ 12: NHU CẦU THEO TÌNH TRẠNG THỜI TIẾT
# ==========================================================

weather_avg = (
    df.groupby("weathersit")["cnt"]
    .mean()
    .reindex([1, 2, 3, 4])
)

fig, ax = plt.subplots()

ax.bar(
    ["Muc 1", "Muc 2", "Muc 3", "Muc 4"],
    weather_avg.values,
    edgecolor="black"
)

ax.set_title(
    "Số lượt thuê xe trung bình theo tình trạng thời tiết",
    fontsize=15
)
ax.set_xlabel("Mã tình trạng thời tiết")
ax.set_ylabel("Số lượt thuê xe trung bình")
ax.grid(axis="y", alpha=0.3)

save_plot(fig, "12_demand_by_weather.png")


# ==========================================================
# 16. BIỂU ĐỒ 13: MA TRẬN TƯƠNG QUAN
# ==========================================================

# Không đưa instant, casual, registered vào biểu đồ:
# casual + registered = cnt, vì vậy hai cột này có thể
# gây hiểu nhầm khi phân tích mối tương quan với biến mục tiêu.

correlation_columns = [
    "cnt",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "hr",
    "weekday",
    "mnth",
    "workingday",
    "holiday"
]

correlation_columns = [
    col for col in correlation_columns
    if col in df.columns
]

corr = df[correlation_columns].corr()

fig, ax = plt.subplots(figsize=(11, 9))

im = ax.imshow(
    corr.values,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1
)

ax.set_title(
    "Ma trận tượng quan giữa các thuộc tính",
    fontsize=15
)

ax.set_xticks(range(len(corr.columns)))
ax.set_xticklabels(
    corr.columns,
    rotation=45,
    ha="right"
)

ax.set_yticks(range(len(corr.columns)))
ax.set_yticklabels(corr.columns)

# Hiển thị hệ số tương quan trên từng ô
for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        ax.text(
            j,
            i,
            f"{corr.iloc[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

fig.colorbar(
    im,
    ax=ax,
    label="Hệ số tương quan"
)

save_plot(fig, "13_correlation_heatmap.png")


# ==========================================================
# 17. BIỂU ĐỒ 14: XU HƯỚNG NHU CẦU THUÊ XE THEO THỜI GIAN
# ==========================================================

daily_demand = (
    df.set_index("datetime")["cnt"]
    .resample("D")
    .mean()
)

rolling_7 = daily_demand.rolling(
    window=7,
    min_periods=1
).mean()

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    daily_demand.index,
    daily_demand.values,
    alpha=0.35,
    linewidth=0.8,
    label="Số lượt thuê xe trung bình mỗi ngày"
)

ax.plot(
    rolling_7.index,
    rolling_7.values,
    linewidth=2,
    label="Trung binh truot 7 ngay"
)

ax.set_title(
    "Xu hướng nhu cầu thuê xe theo thời gian",
    fontsize=15
)
ax.set_xlabel("Thời gian")
ax.set_ylabel("Số lượt thuê xe trung bình")
ax.legend()
ax.grid(alpha=0.3)

save_plot(fig, "14_demand_trend_over_time.png")


# ==========================================================
# 18. HOÀN THÀNH
# ==========================================================

print("\n" + "=" * 60)
print("DA HOAN THANH TAO BIEU DO!")
print("Thu muc luu:", OUTPUT_DIR)
print("Tong so bieu do: 14")
print("=" * 60)
