# BikeFlow AI – Dự báo nhu cầu thuê xe đạp theo giờ

BikeFlow AI dự báo số lượt thuê xe theo giờ (`cnt`) bằng Linear Regression, Random Forest, XGBoost, LSTM và GRU. Ứng dụng chạy trên máy cá nhân với FastAPI và giao diện HTML, CSS, JavaScript.

**Muốn xem ngay giao diện?** Bản dự án này đã có `data/hour.csv`, 5 mô hình và các báo cáo. Làm theo mục 1 và 2. Chỉ chạy `main.py` khi muốn huấn luyện lại.

![So sánh số lượt thuê thực tế và dự báo trên tập kiểm tra](outputs/actual_vs_predicted.png)

## 1. Cài đặt trên Windows

1. Cài [Python 3.13 bản 64-bit](https://www.python.org/downloads/windows/) có Python Launcher. Có thể dùng [VS Code](https://code.visualstudio.com/) để mở dự án.
2. Giải nén dự án vào thư mục có quyền ghi, ví dụ `D:\bike_sharing_forecast`. Nếu đã tải bằng Git, dùng luôn thư mục vừa tải.
3. Mở thư mục chứa trực tiếp `app.py`, `requirements.txt`, `data` và `web` trong File Explorer. Bấm thanh địa chỉ, gõ `powershell`, nhấn Enter. Trong VS Code có thể chọn **File → Open Folder** rồi **Terminal → New Terminal**.
4. Kiểm tra phiên bản Python và vị trí hiện tại.

```powershell
py -3.13 --version
Test-Path .\app.py
Test-Path .\data\hour.csv
```

Hai lệnh cuối cần trả về `True`. Nếu dùng bản lưu cũ có sẵn thư mục `.venv` từ máy khác, hãy chuyển thư mục đó ra ngoài dự án trước khi tạo môi trường mới.

### Cài thư viện lần đầu

Chạy lần lượt trong PowerShell có kết nối Internet. TensorFlow có dung lượng lớn nên bước cài đặt có thể mất vài phút.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Nếu thấy `No broken requirements found.`, các thư viện đã cài đáp ứng những phụ thuộc được khai báo. Các lệnh dùng trực tiếp Python trong `.venv` nên không cần chạy `Activate.ps1`. Trong VS Code, nhấn **Ctrl + Shift + P → Python: Select Interpreter** rồi chọn `.venv\Scripts\python.exe`.

## 2. Chạy web và thử dự báo

Mỗi lần mở lại chương trình, mở PowerShell tại thư mục dự án rồi chạy đúng một lệnh.

```powershell
.\.venv\Scripts\python.exe app.py
```

Đợi dòng `Application startup complete` rồi mở [http://127.0.0.1:8000](http://127.0.0.1:8000). Giữ cửa sổ PowerShell mở trong lúc sử dụng. Nếu cổng 8000 đang bận, ứng dụng tự tìm cổng khác. Dùng địa chỉ in trong terminal cho cả ba đường dẫn bên dưới.

| Đường dẫn | Cách kiểm tra |
| --- | --- |
| [Trang chủ](http://127.0.0.1:8000/) | Giao diện BikeFlow AI xuất hiện |
| [Trạng thái](http://127.0.0.1:8000/api/health) | Khi sẵn sàng, API trả về `{"status":"ok","ready":true}` |
| [Tài liệu API](http://127.0.0.1:8000/docs) | Chọn một API, nhấn **Try it out** rồi **Execute** để thử |

1. Mở thẻ **Dự báo thời gian thực**, kiểm tra ngày và giờ.
2. Giữ nguồn thời tiết **Mặc định thông minh (Lịch sử UCI)** để thử mà không cần khóa API.
3. Nhấn **Dự đoán ngay**. Xem biểu đồ và bảng dự báo theo giờ bên dưới.
4. Nhấn **Ctrl + C** trong PowerShell khi muốn dừng máy chủ.

Để dùng thời tiết trực tuyến, chọn Open-Meteo hoặc OpenWeatherMap và nhập thành phố. OpenWeatherMap cần khóa API, có thể nhập trên giao diện hoặc đặt biến môi trường `OPENWEATHER_API_KEY` trước khi khởi động. Không lưu khóa trong mã nguồn hay đưa lên GitHub.

**Giới hạn của dự báo** — Dữ liệu huấn luyện thuộc hệ thống Capital Bikeshare giai đoạn 2011–2012. Chọn Hà Nội chỉ thay đổi thông tin đầu vào như thời tiết. Cần dữ liệu thuê xe địa phương để đánh giá độ chính xác tại Hà Nội.

## 3. Huấn luyện lại và tạo biểu đồ

Ứng dụng nạp các mô hình có sẵn khi khởi động và có thể tự huấn luyện mô hình còn thiếu. Chỉ nạp tệp mô hình từ nguồn tin cậy. Nếu thay dữ liệu, hãy huấn luyện lại để tránh dùng kết quả cũ.

Dừng máy chủ, sao lưu thư mục `outputs` ra ngoài dự án nếu muốn giữ kết quả trước đó. Chạy lệnh tương ứng với công việc cần làm.

| Công việc | Lệnh PowerShell |
| --- | --- |
| Huấn luyện lại 5 mô hình và ghi báo cáo | `.\.venv\Scripts\python.exe main.py` |
| Tạo lại 14 biểu đồ phân tích dữ liệu | `.\.venv\Scripts\python.exe visualize_data.py` |
| Mở lại web | `.\.venv\Scripts\python.exe app.py` |

Dữ liệu được chia theo thời gian thành 70% huấn luyện, 20% xác thực và 10% kiểm tra. Để dự báo giờ t, chương trình dùng lịch của giờ t cùng các quan sát đến giờ t−1. Các cột `casual` và `registered` không được dùng để dự báo tổng lượt thuê.

| Tệp hoặc thư mục | Nội dung |
| --- | --- |
| `data/hour.csv` | 17.379 dòng dữ liệu theo giờ, chưa tính tiêu đề |
| `app.py`, `web/` | Máy chủ FastAPI và giao diện web |
| `forecast_engine.py`, `weather_service.py` | Xử lý dự báo và lấy dữ liệu thời tiết |
| `outputs/artifacts/` | Ba mô hình dạng bảng và bộ chuẩn hóa dữ liệu |
| `outputs/lstm_model.keras`, `outputs/gru_model.keras` | Hai mô hình mạng nơ-ron |
| `outputs/model_comparison.csv` | MAE, RMSE, sMAPE và R² trên tập xác thực và kiểm tra |
| `outputs/test_predictions.csv`, `outputs/eda/` | Dự báo trên tập kiểm tra và các biểu đồ phân tích |

**Nguồn dữ liệu** — Fanaee-T, H. (2013). [Bike Sharing](https://doi.org/10.24432/C5W894). UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Nếu thiếu dữ liệu, tải và giải nén bộ dữ liệu, lấy `hour.csv` đặt vào `data/`. Tệp `day.csv` có độ phân giải theo ngày nên không phù hợp.

## 4. Đưa dự án lên GitHub lần đầu

Các bước sau dành cho chủ dự án có thư mục đã giải nén và muốn tạo kho mới. Người chỉ cần chạy chương trình có thể bỏ qua.

1. Cài [Git for Windows](https://git-scm.com/download/win), mở lại PowerShell tại thư mục chứa `app.py`, chạy `git --version`.
2. Đăng nhập GitHub và mở [New repository](https://github.com/new). Đặt tên `bike_sharing_forecast`. Chọn **Private** nếu chỉ muốn chia sẻ với người được mời hoặc **Public** nếu muốn công khai.
3. Để kho trống bằng cách tắt **Add README**, chọn **No .gitignore** và **No license**. Nhấn **Create repository**. Sao chép đường dẫn **HTTPS** trong phần **Quick setup**.
4. Kiểm tra thư mục dự án có `.gitignore` đi kèm. Tệp này loại môi trường Python, bộ nhớ đệm, cấu hình máy và tệp nén. Giữ lại `data/`, `web/` và `outputs/` để người tải về có thể sử dụng mô hình đã huấn luyện.

Nếu đây là lần đầu dùng Git, thay tên và email sau bằng thông tin của bạn. Có thể dùng địa chỉ noreply trong **GitHub → Settings → Emails**. Cấu hình này chỉ áp dụng cho kho hiện tại.

```powershell
git init -b main
git config user.name "Tên của bạn"
git config user.email "email@example.com"
git add .
git status --short
git ls-files -- .venv __pycache__ .env
```

Lệnh cuối cần trả về danh sách trống. Kiểm tra danh sách ở bước trên có `README.md`, `app.py`, `data/hour.csv`, `web/` và các tệp mô hình. Nếu thấy khóa API hoặc tệp riêng tư, dừng lại và loại chúng khỏi danh sách trước khi commit.

Thay toàn bộ URL ví dụ bên dưới bằng URL HTTPS vừa sao chép. Chạy từng dòng, kiểm tra địa chỉ ở `git remote -v` rồi mới đẩy mã.

```powershell
git commit -m "Thêm BikeFlow AI, dữ liệu, mô hình và hướng dẫn cài đặt"
git remote add origin https://github.com/TEN_GITHUB/bike_sharing_forecast.git
git remote -v
git push -u origin main
```

Nếu Git mở trình duyệt, đăng nhập đúng tài khoản GitHub và xác nhận. Tải lại trang kho, kiểm tra nhánh `main` và README hiển thị bên dưới danh sách tệp. GitHub lưu mã nguồn. Để sử dụng web, người tải về vẫn cần chạy ứng dụng theo mục 1–2.

### Những lần cập nhật sau

```powershell
git add .
git status --short
git commit -m "Cập nhật chức năng dự báo"
git push
```

Đổi nội dung commit theo thay đổi thực tế. Nếu chỉ sửa README, dùng `git add README.md` thay cho `git add .`.

## 5. Xử lý lỗi thường gặp

| Hiện tượng | Cách xử lý |
| --- | --- |
| Không nhận lệnh `py` | Kiểm tra Python Launcher, mở lại PowerShell. Nếu `python --version` trả về Python 3.13, dùng `python -m venv .venv`. |
| `ModuleNotFoundError` | Chạy lại lệnh cài thư viện ở mục 1 bằng đúng Python trong `.venv`. |
| Lỗi khi nạp mô hình hoặc cảnh báo khác phiên bản | Bản gốc dùng scikit-learn 1.9.1, XGBoost 3.4.1, TensorFlow 2.21.0 và Keras 3.15.1. Nếu không tương thích, chuyển `outputs` ra ngoài dự án, chạy lại cả hai lệnh tạo kết quả ở mục 3 rồi mở web. |
| Không mở được trang | Kiểm tra terminal còn chạy và dùng đúng cổng. Có thể chỉ định cổng bằng `.\.venv\Scripts\python.exe app.py --port 8080`. |
| GitHub cảnh báo tệp lớn | Mô hình Random Forest khoảng 82,6 MiB. Dùng Git theo mục 4 vì trình duyệt chỉ nhận tối đa 25 MiB mỗi tệp. GitHub cảnh báo trên 50 MiB và chặn tệp trên 100 MiB với Git thông thường. |
| `remote origin already exists` | Chạy `git remote -v`. Nếu đúng URL, bỏ qua bước thêm origin. Nếu sai, dùng `git remote set-url origin URL_DUNG` với địa chỉ thật. |
| Push bị từ chối do kho đã có commit | Kiểm tra nội dung kho từ xa. Nếu chưa quen hợp nhất lịch sử, tạo kho trống khác, đổi URL origin rồi đẩy lại. Tránh dùng `--force` vì có thể làm mất thay đổi trên GitHub. |

Tham khảo [hướng dẫn đưa mã nguồn lên GitHub](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github) và [giới hạn kích thước tệp](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
