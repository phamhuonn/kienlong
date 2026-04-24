"""
prediction_helper.py — FastAPI Edition
---------------------------------------
Mô-đun hỗ trợ chấm điểm tín dụng cho REST API nội bộ.

Bản FastAPI này giống logic với bản Streamlit nhưng được tổ chức
để phục vụ qua HTTP, với import path tuyệt đối.

Tác giả : Phạm Thu Hương — Ngân hàng TMCP Kiên Long, PGD Hải Châu
Phiên bản: 2.1.0
"""

import os
import joblib
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Đường dẫn artifact
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT = os.path.join(BASE_DIR, '..', 'artifacts', 'model_data.joblib')

# Thang điểm
DIEM_CO_SO   = 300
DO_DAI_THANG = 600

# Bảng xếp hạng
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
# Tải artifact
# ---------------------------------------------------------------------------

def _tai_artifact(duong_dan: str) -> dict:
    if not os.path.exists(duong_dan):
        raise FileNotFoundError(
            f"Artifact không tồn tại: {duong_dan}. "
            "Chạy notebook huấn luyện để tạo artifact trước."
        )
    return joblib.load(duong_dan)


_artifact           = _tai_artifact(ARTIFACT)
mo_hinh             = _artifact['model']
bo_chuan_hoa        = _artifact.get('scaler')
danh_sach_dac_trung = _artifact.get('features', [])
cot_chuan_hoa       = _artifact.get('cols_to_scale', [])
nguong_pd           = _artifact.get('threshold', 0.5)
ten_mo_hinh         = _artifact.get('champion_name', 'unknown')


# ---------------------------------------------------------------------------
# Hàm chính
# ---------------------------------------------------------------------------

def chuan_bi_du_lieu(
    tuoi, thu_nhap, so_tien_vay, ky_han_thang,
    dpd_trung_binh, ty_le_qua_han, ty_le_su_dung_han_muc,
    so_tai_khoan_mo, loai_cu_tru, muc_dich_vay, loai_khoan_vay,
) -> pd.DataFrame:
    """Chuyển đổi tham số đầu vào thành DataFrame tương thích với mô hình."""
    ty_le_vay_tren_thu_nhap = so_tien_vay / thu_nhap if thu_nhap > 0 else 0.0

    gia_tri_goc = {
        'age'                      : tuoi,
        'income'                   : thu_nhap,
        'loan_amount'              : so_tien_vay,
        'loan_tenure_months'       : ky_han_thang,
        'number_of_open_accounts'  : so_tai_khoan_mo,
        'credit_utilization_ratio' : ty_le_su_dung_han_muc,
        'loan_to_income'           : ty_le_vay_tren_thu_nhap,
        'delinquency_ratio'        : ty_le_qua_han,
        'avg_dpd_per_delinquency'  : dpd_trung_binh,
        'residence_type_Owned'     : 1 if loai_cu_tru  == 'Owned'     else 0,
        'residence_type_Rented'    : 1 if loai_cu_tru  == 'Rented'    else 0,
        'loan_purpose_Education'   : 1 if muc_dich_vay == 'Education' else 0,
        'loan_purpose_Home'        : 1 if muc_dich_vay == 'Home'      else 0,
        'loan_purpose_Personal'    : 1 if muc_dich_vay == 'Personal'  else 0,
        'loan_type_Unsecured'      : 1 if loai_khoan_vay == 'Unsecured' else 0,
        'residence_type'           : loai_cu_tru,
        'loan_purpose'             : muc_dich_vay,
        'loan_type'                : loai_khoan_vay,
    }

    dac_trung_can_dung = danh_sach_dac_trung
    if hasattr(mo_hinh, 'named_steps') and 'prep' in mo_hinh.named_steps:
        prep = mo_hinh.named_steps['prep']
        if hasattr(prep, 'transformers_'):
            dac_trung_can_dung = []
            for _, _, cols in prep.transformers_:
                if isinstance(cols, list):
                    dac_trung_can_dung.extend(cols)

    du_lieu = {
        col: gia_tri_goc.get(col, np.nan)
        for col in dac_trung_can_dung
    } if dac_trung_can_dung else gia_tri_goc

    df = pd.DataFrame([du_lieu])

    if bo_chuan_hoa is not None and cot_chuan_hoa:
        cot_co_mat = [c for c in cot_chuan_hoa if c in df.columns]
        if cot_co_mat:
            df[cot_co_mat] = bo_chuan_hoa.transform(df[cot_co_mat])

    if danh_sach_dac_trung:
        thieu = [c for c in danh_sach_dac_trung if c not in df.columns]
        for c in thieu:
            df[c] = np.nan
        df = df[danh_sach_dac_trung]

    return df


def _xep_hang(diem: float) -> tuple[str, str]:
    for nguong, ma, mo_ta in BANG_XEP_HANG:
        if diem >= nguong:
            return ma, mo_ta
    return 'D', 'Mất vốn — Từ chối'


def du_doan(
    tuoi, thu_nhap, so_tien_vay, ky_han_thang,
    dpd_trung_binh, ty_le_qua_han, ty_le_su_dung_han_muc,
    so_tai_khoan_mo, loai_cu_tru, muc_dich_vay, loai_khoan_vay,
) -> tuple:
    """
    Trả về (xac_suat_vo_no, diem_tin_dung, xep_hang, mo_ta_xep_hang,
             khuyen_nghi, nguong_pd, ten_mo_hinh).
    """
    df = chuan_bi_du_lieu(
        tuoi, thu_nhap, so_tien_vay, ky_han_thang,
        dpd_trung_binh, ty_le_qua_han, ty_le_su_dung_han_muc,
        so_tai_khoan_mo, loai_cu_tru, muc_dich_vay, loai_khoan_vay,
    )

    if hasattr(mo_hinh, 'predict_proba'):
        xac_suat = float(mo_hinh.predict_proba(df)[0, 1])
    else:
        logit = np.dot(df.values, mo_hinh.coef_.T) + mo_hinh.intercept_
        xac_suat = float(1 / (1 + np.exp(-logit)))

    xac_suat_khong_vo_no = 1.0 - xac_suat
    diem = int(DIEM_CO_SO + xac_suat_khong_vo_no * DO_DAI_THANG)
    hang, mo_ta = _xep_hang(diem)
    khuyen_nghi = 'PHÊ DUYỆT' if xac_suat < nguong_pd else 'THẨM ĐỊNH KỸ / TỪ CHỐI'

    return xac_suat, diem, hang, mo_ta, khuyen_nghi, nguong_pd, ten_mo_hinh


# Alias tương thích ngược
def predict(age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
            delinquency_ratio, credit_utilization_ratio, num_open_accounts,
            residence_type, loan_purpose, loan_type):
    pd_val, diem, hang, _, khuyen_nghi, nguong, ten = du_doan(
        age, income, loan_amount, loan_tenure_months, avg_dpd_per_delinquency,
        delinquency_ratio, credit_utilization_ratio, num_open_accounts,
        residence_type, loan_purpose, loan_type,
    )
    return pd_val, diem, hang, khuyen_nghi, nguong, ten
