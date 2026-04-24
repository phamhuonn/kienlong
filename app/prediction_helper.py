"""
prediction_helper.py
--------------------
Mô-đun hỗ trợ chấm điểm tín dụng cho ứng dụng Streamlit nội bộ.

Chức năng:
  - Tải mô hình champion (Logistic Regression hoặc Random Forest) đã huấn luyện
    từ file artifact.
  - Chuẩn bị dữ liệu đầu vào từ form nhập liệu của chuyên viên tín dụng.
  - Tính xác suất vỡ nợ (PD), điểm tín dụng và xếp hạng theo thang nội bộ.

Tác giả : Phạm Thu Hương — Ngân hàng TMCP Kiên Long, PGD Hải Châu
Phiên bản: 2.1.0
"""

import os
import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Hằng số cấu hình
# ---------------------------------------------------------------------------

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
ARTIFACT   = os.path.join(BASE_DIR, '..', 'artifacts', 'model_data.joblib')

# Thang điểm tín dụng nội bộ: [300 – 900]
DIEM_CO_SO    = 300
DO_DAI_THANG  = 600

# Bảng xếp hạng nội bộ theo thang điểm
BANG_XEP_HANG = [
    (800, 'AAA', 'Xuất sắc — Rủi ro rất thấp'),
    (750, 'AA',  'Tốt — Rủi ro thấp'),
    (700, 'A',   'Khá — Rủi ro chấp nhận được'),
    (650, 'BBB', 'Trung bình khá — Cần xem xét thêm'),
    (600, 'BB',  'Trung bình — Thẩm định kỹ'),
    (550, 'B',   'Dưới trung bình — Rủi ro cao'),
    (500, 'CCC', 'Yếu — Rủi ro rất cao'),
    (450, 'CC',  'Kém — Tiềm năng mất vốn'),
    (400, 'C',   'Rất kém — Gần như mất vốn'),
    (  0, 'D',   'Mất vốn — Từ chối'),
]

# ---------------------------------------------------------------------------
# Tải artifact mô hình
# ---------------------------------------------------------------------------

def _tai_artifact(duong_dan: str) -> dict:
    """Tải file artifact .joblib và trả về dictionary chứa mô hình + metadata."""
    if not os.path.exists(duong_dan):
        raise FileNotFoundError(
            f"Không tìm thấy artifact: {duong_dan}\n"
            "Vui lòng chạy notebook huấn luyện để tạo artifact trước."
        )
    return joblib.load(duong_dan)


_artifact      = _tai_artifact(ARTIFACT)
mo_hinh        = _artifact['model']
bo_chuan_hoa   = _artifact.get('scaler')
danh_sach_dac_trung = _artifact.get('features', [])
cot_chuan_hoa  = _artifact.get('cols_to_scale', [])
nguong_pd      = _artifact.get('threshold', 0.5)
ten_mo_hinh    = _artifact.get('champion_name', 'unknown')


# ---------------------------------------------------------------------------
# Chuẩn bị dữ liệu đầu vào
# ---------------------------------------------------------------------------

def chuan_bi_du_lieu(
    tuoi: int,
    thu_nhap: float,
    so_tien_vay: float,
    ky_han_thang: int,
    dpd_trung_binh: float,
    ty_le_qua_han: float,
    ty_le_su_dung_han_muc: float,
    so_tai_khoan_mo: int,
    loai_cu_tru: str,
    muc_dich_vay: str,
    loai_khoan_vay: str,
) -> pd.DataFrame:
    """
    Chuyển đổi thông tin hồ sơ khách hàng thành DataFrame tương thích với mô hình.

    Tham số
    -------
    tuoi                  : Tuổi khách hàng (năm)
    thu_nhap              : Thu nhập hàng tháng (VND)
    so_tien_vay           : Số tiền đề nghị vay (VND)
    ky_han_thang          : Kỳ hạn vay (tháng)
    dpd_trung_binh        : Số ngày quá hạn trung bình mỗi lần chậm trả
    ty_le_qua_han         : Tỷ lệ kỳ quá hạn trên tổng kỳ (%)
    ty_le_su_dung_han_muc : Tỷ lệ sử dụng hạn mức tín dụng hiện tại (%)
    so_tai_khoan_mo       : Số tài khoản vay đang mở
    loai_cu_tru           : Loại cư trú ('Owned' / 'Rented' / 'Mortgage')
    muc_dich_vay          : Mục đích vay ('Home' / 'Personal' / 'Education' / 'Auto')
    loai_khoan_vay        : Loại khoản vay ('Secured' / 'Unsecured')

    Trả về
    ------
    pd.DataFrame với đúng các cột mà mô hình yêu cầu.
    """
    ty_le_vay_tren_thu_nhap = so_tien_vay / thu_nhap if thu_nhap > 0 else 0.0

    gia_tri_goc = {
        'age'                        : tuoi,
        'income'                     : thu_nhap,
        'loan_amount'                : so_tien_vay,
        'loan_tenure_months'         : ky_han_thang,
        'number_of_open_accounts'    : so_tai_khoan_mo,
        'credit_utilization_ratio'   : ty_le_su_dung_han_muc,
        'loan_to_income'             : ty_le_vay_tren_thu_nhap,
        'delinquency_ratio'          : ty_le_qua_han,
        'avg_dpd_per_delinquency'    : dpd_trung_binh,
        # One-hot encoding cho biến phân loại
        'residence_type_Owned'       : 1 if loai_cu_tru  == 'Owned'     else 0,
        'residence_type_Rented'      : 1 if loai_cu_tru  == 'Rented'    else 0,
        'loan_purpose_Education'     : 1 if muc_dich_vay == 'Education' else 0,
        'loan_purpose_Home'          : 1 if muc_dich_vay == 'Home'      else 0,
        'loan_purpose_Personal'      : 1 if muc_dich_vay == 'Personal'  else 0,
        'loan_type_Unsecured'        : 1 if loai_khoan_vay == 'Unsecured' else 0,
        # Biến thô — dùng khi artifact là pipeline có preprocessor
        'residence_type'             : loai_cu_tru,
        'loan_purpose'               : muc_dich_vay,
        'loan_type'                  : loai_khoan_vay,
    }

    # Xác định danh sách cột theo cấu hình artifact
    dac_trung_can_dung = danh_sach_dac_trung

    # Trường hợp artifact là sklearn Pipeline có bước preprocessor
    if hasattr(mo_hinh, 'named_steps') and 'prep' in mo_hinh.named_steps:
        prep = mo_hinh.named_steps['prep']
        if hasattr(prep, 'transformers_'):
            dac_trung_can_dung = []
            for _, _, cols in prep.transformers_:
                if isinstance(cols, list):
                    dac_trung_can_dung.extend(cols)

    # Xây dựng dict kết quả
    du_lieu = {
        col: gia_tri_goc.get(col, np.nan)
        for col in dac_trung_can_dung
    } if dac_trung_can_dung else gia_tri_goc

    df = pd.DataFrame([du_lieu])

    # Chuẩn hoá các cột số nếu artifact kèm scaler riêng
    if bo_chuan_hoa is not None and cot_chuan_hoa:
        cot_co_mat = [c for c in cot_chuan_hoa if c in df.columns]
        if cot_co_mat:
            df[cot_co_mat] = bo_chuan_hoa.transform(df[cot_co_mat])

    # Đảm bảo đúng thứ tự cột mà mô hình mong đợi
    if danh_sach_dac_trung:
        thieu = [c for c in danh_sach_dac_trung if c not in df.columns]
        for c in thieu:
            df[c] = np.nan
        df = df[danh_sach_dac_trung]

    return df


# ---------------------------------------------------------------------------
# Tính điểm tín dụng & xếp hạng
# ---------------------------------------------------------------------------

def _xep_hang(diem: float) -> tuple[str, str]:
    """Trả về (mã xếp hạng, mô tả) dựa trên điểm tín dụng."""
    for nguong, ma, mo_ta in BANG_XEP_HANG:
        if diem >= nguong:
            return ma, mo_ta
    return 'D', 'Mất vốn — Từ chối'


def tinh_diem_tin_dung(df_dau_vao: pd.DataFrame) -> tuple[float, int, str, str, str]:
    """
    Tính điểm tín dụng từ DataFrame đã chuẩn bị.

    Trả về
    ------
    (xac_suat_vo_no, diem_tin_dung, xep_hang, mo_ta_xep_hang, khuyen_nghi)
    """
    if hasattr(mo_hinh, 'predict_proba'):
        xac_suat_vo_no = float(mo_hinh.predict_proba(df_dau_vao)[0, 1])
    else:
        # Fallback cho mô hình tuyến tính không có predict_proba
        logit = np.dot(df_dau_vao.values, mo_hinh.coef_.T) + mo_hinh.intercept_
        xac_suat_vo_no = float(1 / (1 + np.exp(-logit)))

    xac_suat_khong_vo_no = 1.0 - xac_suat_vo_no
    diem_tin_dung = int(DIEM_CO_SO + xac_suat_khong_vo_no * DO_DAI_THANG)
    xep_hang, mo_ta_xep_hang = _xep_hang(diem_tin_dung)

    if xac_suat_vo_no < nguong_pd:
        khuyen_nghi = 'PHÊ DUYỆT'
    else:
        khuyen_nghi = 'THẨM ĐỊNH KỸ / TỪ CHỐI'

    return xac_suat_vo_no, diem_tin_dung, xep_hang, mo_ta_xep_hang, khuyen_nghi


# ---------------------------------------------------------------------------
# Hàm chính: du_doan()
# ---------------------------------------------------------------------------

def du_doan(
    tuoi: int,
    thu_nhap: float,
    so_tien_vay: float,
    ky_han_thang: int,
    dpd_trung_binh: float,
    ty_le_qua_han: float,
    ty_le_su_dung_han_muc: float,
    so_tai_khoan_mo: int,
    loai_cu_tru: str,
    muc_dich_vay: str,
    loai_khoan_vay: str,
) -> tuple[float, int, str, str, str, float, str]:
    """
    Thực hiện toàn bộ quy trình chấm điểm tín dụng cho một hồ sơ.

    Trả về
    ------
    (xac_suat_vo_no, diem_tin_dung, xep_hang, mo_ta_xep_hang,
     khuyen_nghi, nguong_pd_hien_tai, ten_mo_hinh_champion)
    """
    df = chuan_bi_du_lieu(
        tuoi, thu_nhap, so_tien_vay, ky_han_thang,
        dpd_trung_binh, ty_le_qua_han, ty_le_su_dung_han_muc,
        so_tai_khoan_mo, loai_cu_tru, muc_dich_vay, loai_khoan_vay,
    )
    pd_val, diem, hang, mo_ta, khuyen_nghi = tinh_diem_tin_dung(df)
    return pd_val, diem, hang, mo_ta, khuyen_nghi, nguong_pd, ten_mo_hinh


# ---------------------------------------------------------------------------
# Alias tương thích ngược (cho FastAPI / các caller cũ)
# ---------------------------------------------------------------------------

def predict(age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
            delinquency_ratio, credit_utilization_ratio, num_open_accounts,
            residence_type, loan_purpose, loan_type):
    """Alias giữ tương thích ngược với giao diện cũ (trả về 6 giá trị)."""
    pd_val, diem, hang, _, khuyen_nghi, nguong, ten = du_doan(
        age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
        delinquency_ratio, credit_utilization_ratio, num_open_accounts,
        residence_type, loan_purpose, loan_type,
    )
    return pd_val, diem, hang, khuyen_nghi, nguong, ten