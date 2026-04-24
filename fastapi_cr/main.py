"""
main.py — FastAPI Credit Scoring Service
-----------------------------------------
REST API nội bộ phục vụ chấm điểm tín dụng khách hàng cá nhân.

Được tích hợp vào hệ thống CoreBanking nội bộ của Ngân hàng TMCP Kiên Long,
Phòng Giao dịch Hải Châu, nhằm hỗ trợ tự động hoá quy trình thẩm định
hồ sơ vay vốn cá nhân với độ chính xác cao.

Endpoints:
  GET  /ping                  — Kiểm tra kết nối
  GET  /health                — Trạng thái dịch vụ
  GET  /info                  — Thông tin mô hình đang vận hành
  POST /v1/scoring/predict    — Chấm điểm tín dụng (endpoint chính)
  POST /predict_credit_risk   — Alias tương thích ngược

Tác giả : Phạm Thu Hương — Ngân hàng TMCP Kiên Long, PGD Hải Châu
Phiên bản: 2.1.0
"""

import os
from datetime import datetime

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from prediction_helper import (
    du_doan,
    nguong_pd,
    ten_mo_hinh,
    BANG_XEP_HANG,
)

# ---------------------------------------------------------------------------
# Khởi tạo ứng dụng
# ---------------------------------------------------------------------------

app = FastAPI(
    title="KienlongBank — Dịch vụ Chấm điểm Tín dụng Cá nhân",
    description=(
        "## 🏦 API Chấm điểm Tín dụng Khách hàng Cá nhân\n\n"
        "REST API nội bộ hỗ trợ thẩm định hồ sơ vay vốn cá nhân tại "
        "**Ngân hàng TMCP Kiên Long — Phòng Giao dịch Hải Châu**.\n\n"
        "### 🤖 Mô hình áp dụng\n"
        "- **Logistic Regression** và **Random Forest**\n"
        "- Huấn luyện trên tập dữ liệu lịch sử khách hàng nội bộ\n"
        "- Thang điểm: **300 – 900** | Xếp hạng: **AAA → D**\n\n"
        "### ⚠️ Lưu ý\n"
        "Kết quả chấm điểm mang tính hỗ trợ quyết định và **phải** "
        "được phê duyệt theo đúng thẩm quyền quy định của ngân hàng."
    ),
    version="3.0.0",
    contact={
        "name" : "Phạm Thu Hương — Kiên Long Bank",
        "email": "huongpt@kienlongbank.com",
    },
    license_info={
        "name": "Nội bộ — Chỉ sử dụng trong hệ thống Kiên Long Bank",
    },
    docs_url="/docs",
    redoc_url="/redoc",
    swagger_ui_parameters={
        "defaultModelsExpandDepth": -1,
        "docExpansion": "list",
        "filter": True,
        "syntaxHighlight.theme": "monokai",
    },
)

# ---------------------------------------------------------------------------
# CORS — cho phép frontend (file://, localhost...) gọi API
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_SERVICE_START = datetime.utcnow().isoformat() + "Z"


# ---------------------------------------------------------------------------
# Schema request / response
# ---------------------------------------------------------------------------

class HoSoVay(BaseModel):
    """Thông tin hồ sơ vay vốn cá nhân cần chấm điểm."""

    tuoi: int = Field(
        ..., ge=18, le=70,
        description="Tuổi khách hàng tại thời điểm nộp hồ sơ (18–70 tuổi)",
        alias="age",
    )
    thu_nhap: float = Field(
        ..., gt=0,
        description="Thu nhập hàng tháng thực nhận (VND, phải > 0)",
        alias="income",
    )
    so_tien_vay: float = Field(
        ..., gt=0,
        description="Số tiền đề nghị vay (VND)",
        alias="loan_amount",
    )
    ky_han_thang: int = Field(
        ..., ge=3, le=360,
        description="Kỳ hạn vay tính theo tháng (3–360 tháng)",
        alias="loan_tenure_months",
    )
    dpd_trung_binh: float = Field(
        ..., ge=0,
        description="Số ngày quá hạn trung bình mỗi lần chậm trả (DPD ≥ 0)",
        alias="avg_dpd_per_delinquency",
    )
    ty_le_qua_han: float = Field(
        ..., ge=0, le=100,
        description="Tỷ lệ kỳ quá hạn / tổng kỳ trả nợ (%)",
        alias="delinquency_ratio",
    )
    ty_le_su_dung_han_muc: float = Field(
        ..., ge=0, le=100,
        description="Tỷ lệ sử dụng hạn mức tín dụng hiện tại (%)",
        alias="credit_utilization_ratio",
    )
    so_tai_khoan_mo: int = Field(
        ..., ge=0,
        description="Số tài khoản vay đang hoạt động (không tính khoản vay mới)",
        alias="num_open_accounts",
    )
    loai_cu_tru: str = Field(
        ...,
        description="Loại hình cư trú: 'Owned' | 'Rented' | 'Mortgage'",
        alias="residence_type",
    )
    muc_dich_vay: str = Field(
        ...,
        description="Mục đích vay: 'Home' | 'Personal' | 'Education' | 'Auto'",
        alias="loan_purpose",
    )
    loai_khoan_vay: str = Field(
        ...,
        description="Loại khoản vay: 'Secured' | 'Unsecured'",
        alias="loan_type",
    )

    model_config = {"populate_by_name": True}

    @field_validator('loai_cu_tru')
    @classmethod
    def kiem_tra_loai_cu_tru(cls, v: str) -> str:
        gia_tri_hop_le = {'Owned', 'Rented', 'Mortgage'}
        if v not in gia_tri_hop_le:
            raise ValueError(f"residence_type phải là một trong: {gia_tri_hop_le}")
        return v

    @field_validator('muc_dich_vay')
    @classmethod
    def kiem_tra_muc_dich(cls, v: str) -> str:
        gia_tri_hop_le = {'Home', 'Personal', 'Education', 'Auto'}
        if v not in gia_tri_hop_le:
            raise ValueError(f"loan_purpose phải là một trong: {gia_tri_hop_le}")
        return v

    @field_validator('loai_khoan_vay')
    @classmethod
    def kiem_tra_loai_vay(cls, v: str) -> str:
        gia_tri_hop_le = {'Secured', 'Unsecured'}
        if v not in gia_tri_hop_le:
            raise ValueError(f"loan_type phải là một trong: {gia_tri_hop_le}")
        return v


class KetQuaChamDiem(BaseModel):
    """Kết quả chấm điểm tín dụng đầu ra."""

    xac_suat_vo_no: float    = Field(..., alias="probability",        description="Xác suất vỡ nợ PD [0–1]")
    diem_tin_dung: int        = Field(..., alias="credit_score",      description="Điểm tín dụng [300–900]")
    xep_hang: str             = Field(..., alias="rating",            description="Xếp hạng nội bộ (AAA → D)")
    mo_ta_xep_hang: str       = Field(..., alias="rating_description",description="Mô tả xếp hạng")
    khuyen_nghi: str          = Field(..., alias="decision",          description="Khuyến nghị phê duyệt")
    nguong_pd: float          = Field(..., alias="threshold",         description="Ngưỡng PD áp dụng")
    mo_hinh_champion: str     = Field(..., alias="champion_model",    description="Tên mô hình champion")

    model_config = {"populate_by_name": True}


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get(
    "/ping",
    summary="Kiểm tra kết nối",
    tags=["Hạ tầng"],
)
def ping():
    """Endpoint đơn giản để kiểm tra dịch vụ có đang chạy không."""
    return {"status": "ok", "service": "kienlongbank-credit-scoring-api"}


@app.get(
    "/health",
    summary="Trạng thái dịch vụ",
    tags=["Hạ tầng"],
)
def health():
    """Trả về trạng thái sức khoẻ của dịch vụ (dùng cho load balancer / monitoring)."""
    return {"status": "healthy", "uptime_since": _SERVICE_START}


@app.get(
    "/info",
    summary="Thông tin mô hình vận hành",
    tags=["Hạ tầng"],
)
def info():
    """
    Trả về thông tin về mô hình đang vận hành:
    tên champion, ngưỡng PD, thang điểm và bảng xếp hạng nội bộ.
    """
    return {
        "service"       : "KienlongBank — Credit Scoring API",
        "version"       : "2.1.0",
        "mo_hinh"       : ten_mo_hinh,
        "nguong_pd"     : nguong_pd,
        "thang_diem"    : {"min": 300, "max": 900},
        "bang_xep_hang" : [
            {"diem_tu": nguong, "hang": ma, "mo_ta": mo_ta}
            for nguong, ma, mo_ta in BANG_XEP_HANG
        ],
        "uptime_since"  : _SERVICE_START,
    }


def _thuc_hien_cham_diem(ho_so: HoSoVay) -> KetQuaChamDiem:
    """Hàm nội bộ: gọi prediction helper và đóng gói response."""
    try:
        pd_val, diem, hang, mo_ta, khuyen_nghi, nguong, ten = du_doan(
            ho_so.tuoi,
            ho_so.thu_nhap,
            ho_so.so_tien_vay,
            ho_so.ky_han_thang,
            ho_so.dpd_trung_binh,
            ho_so.ty_le_qua_han,
            ho_so.ty_le_su_dung_han_muc,
            ho_so.so_tai_khoan_mo,
            ho_so.loai_cu_tru,
            ho_so.muc_dich_vay,
            ho_so.loai_khoan_vay,
        )
        return KetQuaChamDiem(
            xac_suat_vo_no  = pd_val,
            diem_tin_dung   = diem,
            xep_hang        = hang,
            mo_ta_xep_hang  = mo_ta,
            khuyen_nghi     = khuyen_nghi,
            nguong_pd       = nguong,
            mo_hinh_champion= ten,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi trong quá trình chấm điểm: {str(exc)}",
        ) from exc


@app.post(
    "/v1/scoring/predict",
    response_model=KetQuaChamDiem,
    summary="Chấm điểm tín dụng (v1)",
    tags=["Chấm điểm"],
)
def cham_diem_v1(ho_so: HoSoVay):
    """
    Nhận hồ sơ vay vốn cá nhân và trả về kết quả chấm điểm tín dụng.

    - **probability**: Xác suất vỡ nợ PD [0–1]
    - **credit_score**: Điểm [300–900]
    - **rating**: Xếp hạng nội bộ (AAA → D)
    - **rating_description**: Mô tả chi tiết xếp hạng
    - **decision**: Khuyến nghị PHÊ DUYỆT / THẨM ĐỊNH KỸ / TỪ CHỐI
    - **threshold**: Ngưỡng PD hiện tại
    - **champion_model**: Mô hình đang được áp dụng
    """
    return _thuc_hien_cham_diem(ho_so)


@app.post(
    "/predict_credit_risk",
    response_model=KetQuaChamDiem,
    summary="Chấm điểm tín dụng (alias tương thích ngược)",
    tags=["Chấm điểm"],
    deprecated=True,
)
def predict_credit_risk(ho_so: HoSoVay):
    """
    Alias tương thích ngược với phiên bản API cũ.
    Khuyến khích chuyển sang dùng `/v1/scoring/predict`.
    """
    return _thuc_hien_cham_diem(ho_so)
