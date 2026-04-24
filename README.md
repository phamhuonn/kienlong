# Hệ thống Chấm điểm Tín dụng Khách hàng Cá nhân

**Ngân hàng TMCP Kiên Long — Phòng Giao dịch Hải Châu**  
*Tác giả:* Phạm Thu Hương

---

Hệ thống chấm điểm tín dụng (*Credit Scoring System*) được thiết kế và tối ưu dành riêng cho hoạt động thẩm định vay vốn cá nhân tại PGD Hải Châu. Dựa trên thuật toán học máy (Logistic Regression và Random Forest), hệ thống tự động dự báo **Xác suất Vỡ nợ (PD)** từ dữ liệu lịch sử khách hàng, từ đó tạo ra báo cáo điểm tín dụng và đánh giá mức độ rủi ro.

## Cấu trúc Hệ thống

```
ml-project-credit-risk-model/
├── app/                        # Giao diện Streamlit cho Cán bộ tín dụng
│   ├── main.py                 # Ứng dụng Streamlit chính
│   └── prediction_helper.py    # Module hỗ trợ chấm điểm (Streamlit)
├── fastapi_cr/                 # Dịch vụ REST API cho tích hợp CoreBanking
│   ├── main.py                 # FastAPI server
│   └── prediction_helper.py    # Module hỗ trợ chấm điểm (API)
├── notebooks/                  # Jupyter Notebook huấn luyện mô hình
│   └── credit_risk_model.ipynb
├── artifacts/                  # Tệp mô hình sau huấn luyện
│   └── model_data.joblib
├── dataset/                    # Dữ liệu thô
│   ├── customers.csv
│   ├── loans.csv
│   └── bureau_data.csv
├── logo_kl_bank.png            # Logo KienlongBank
├── requirements.txt            # Thư viện Python yêu cầu
└── README.md
```

---

## Yêu cầu Hệ thống

- **Python** ≥ 3.9
- **pip** (trình quản lý gói Python)
- Hệ điều hành: Windows / macOS / Linux

---

## Cài đặt Môi trường

**Bước 1:** Clone hoặc tải mã nguồn về máy.

**Bước 2:** Mở terminal tại thư mục gốc `kl-bank-credit-risk-model/`.

**Bước 3:** Tạo môi trường ảo và cài đặt thư viện:

```bash
# Tạo môi trường ảo
python -m venv venv

# Kích hoạt môi trường ảo
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# Cài đặt thư viện yêu cầu
pip install -r requirements.txt
```

> **Lưu ý:** Tất cả lệnh bên dưới đều chạy sau khi đã kích hoạt môi trường ảo.

---

## 1. Huấn luyện Mô hình (Notebook)

> Nếu file `artifacts/model_data.joblib` đã có sẵn, bạn có thể **bỏ qua bước này** và chuyển thẳng sang Bước 2 hoặc 3.

1. Xác nhận 3 file dữ liệu đã có trong thư mục `dataset/`:
   - `customers.csv`
   - `loans.csv`
   - `bureau_data.csv`

2. Mở file `notebooks/credit_risk_model.ipynb` trong **Jupyter Notebook** hoặc **VS Code**.

3. Nhấn **Run All**. Hệ thống sẽ tự động:
   - Làm sạch và xử lý dữ liệu đầu vào.
   - Huấn luyện và đánh giá *Logistic Regression* vs *Random Forest*.
   - Chọn champion model và xuất artifact về `artifacts/model_data.joblib`.

---

## 2. Khởi chạy Ứng dụng Streamlit

Giao diện dành cho Cán bộ tín dụng thẩm định hồ sơ:

```bash
streamlit run app/main.py
```

Ứng dụng sẽ mở tự động tại: **http://localhost:8501**

Giao diện bao gồm:
- Form nhập thông tin hồ sơ khách hàng (tuổi, thu nhập, khoản vay, lịch sử tín dụng).
- Biểu đồ Gauge điểm tín dụng trực quan.
- Kết quả xếp hạng, xác suất vỡ nợ (PD) và khuyến nghị phê duyệt.

---

## 3. Khởi chạy Dịch vụ API (FastAPI)

Dịch vụ REST API phục vụ tích hợp với hệ thống CoreBanking nội bộ.

> ⚠️ **Quan trọng:** Phải `cd` vào thư mục `fastapi_cr/` trước khi chạy.

```bash
cd fastapi_cr
uvicorn main:app --host 127.0.0.1 --port 8000
```

Các đường dẫn sau khi khởi chạy:

| Mục đích | URL |
|:---|:---|
| Kiểm tra kết nối | http://127.0.0.1:8000/ping |
| Trạng thái dịch vụ | http://127.0.0.1:8000/health |
| Thông tin mô hình | http://127.0.0.1:8000/info |
| **Swagger UI (API Docs)** | http://127.0.0.1:8000/docs |
| **Endpoint chấm điểm** | `POST /v1/scoring/predict` |

### Ví dụ Request (JSON)

```json
{
  "age": 32,
  "income": 12000000,
  "loan_amount": 150000000,
  "loan_tenure_months": 36,
  "avg_dpd_per_delinquency": 0,
  "delinquency_ratio": 0,
  "credit_utilization_ratio": 30,
  "num_open_accounts": 1,
  "residence_type": "Owned",
  "loan_purpose": "Home",
  "loan_type": "Secured"
}
```

### Ví dụ Response

```json
{
  "probability": 0.0783,
  "credit_score": 853,
  "rating": "AAA",
  "rating_description": "Xuất sắc — Rủi ro rất thấp",
  "decision": "PHÊ DUYỆT",
  "threshold": 0.6,
  "champion_model": "Random_Forest"
}
```

---

## Thang Điểm Tín dụng & Khuyến nghị (300 – 900)

| Nhóm Rủi Ro | Xếp Hạng | Điểm | Khuyến Nghị Nghiệp Vụ |
|:---|:---:|:---:|:---|
| **Rất Thấp** | **AAA**, **AA** | 750 – 900 | Ưu tiên phê duyệt tự động. |
| **Chấp Nhận** | **A** | 700 – 749 | Phê duyệt thông thường. |
| **Trung Bình** | **BBB**, **BB**, **B** | 550 – 699 | Thẩm định chi tiết chứng minh thu nhập / TSBĐ. |
| **Yếu / Kém** | **CCC**, **CC**, **C** | 400 – 549 | Rủi ro cao. Phê duyệt ngoại lệ hoặc từ chối. |
| **Mất Vốn** | **D** | Dưới 400 | Yêu cầu từ chối ngay lập tức. |

---

## Xử lý Sự cố Thường gặp

| Lỗi | Nguyên nhân | Cách khắc phục |
|:---|:---|:---|
| `ModuleNotFoundError: No module named 'streamlit'` | Chưa cài đặt thư viện | Chạy `pip install -r requirements.txt` |
| `FileNotFoundError: Artifact không tồn tại` | Chưa huấn luyện mô hình | Chạy notebook ở Bước 1 để tạo `model_data.joblib` |
| `ModuleNotFoundError: prediction_helper` (FastAPI) | Chạy uvicorn từ sai thư mục | Phải `cd fastapi_cr` trước khi chạy `uvicorn` |
| Streamlit không mở trình duyệt | Headless server | Mở thủ công `http://localhost:8501` |

---

*Hệ thống được phát triển nội bộ bởi Phạm Thu Hương cho Ngân hàng TMCP Kiên Long — PGD Hải Châu.*  
*Xin vui lòng không tiết lộ tệp Artifact và Dataset dưới bất cứ hình thức nào.*
