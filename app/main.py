"""
main.py — Streamlit App nội bộ
-------------------------------
Hệ thống Chấm điểm Tín dụng Khách hàng Cá nhân
Ngân hàng TMCP Kiên Long — Phòng Giao dịch Hải Châu

Ứng dụng hỗ trợ chuyên viên tín dụng nhập hồ sơ,
chạy mô hình Logistic Regression / Random Forest và
hiển thị kết quả chấm điểm theo thang xếp hạng nội bộ.

Tác giả : Phạm Thu Hương — Ngân hàng TMCP Kiên Long, PGD Hải Châu
Phiên bản: 3.1.0
"""

import os
import base64
import math
import streamlit as st
from prediction_helper import (
    du_doan,
    nguong_pd,
    ten_mo_hinh,
    BANG_XEP_HANG,
)

# ============================================================
# Tải logo KienlongBank → base64
# ============================================================
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_LOGO_PATH = os.path.join(_BASE_DIR, '..', 'logo_kl_bank.png')

def _logo_base64() -> str:
    """Đọc logo và trả về chuỗi base64 data URI."""
    if os.path.exists(_LOGO_PATH):
        with open(_LOGO_PATH, 'rb') as f:
            data = base64.b64encode(f.read()).decode()
        return f"data:image/png;base64,{data}"
    return ""

_LOGO_URI = _logo_base64()

# ============================================================
# Cấu hình trang
# ============================================================
st.set_page_config(
    page_title="KienlongBank • Chấm điểm Tín dụng — PGD Hải Châu",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# BRAND COLORS (from KienlongBank logo)
# Orange: #E8651A → #F28C28
# Blue:   #2A7DE1 → #4DA8E8
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ====== GLOBAL LIGHT/CREAM THEME ====== */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(160deg, #FCFBF9 0%, #FDF8ED 30%, #F5F1E8 60%, #EFE8DA 100%) !important;
}

header[data-testid="stHeader"] {
    background: rgba(252, 251, 249, 0.88) !important;
    backdrop-filter: blur(20px) !important;
    border-bottom: 1px solid rgba(0,0,0,0.04) !important;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(252,251,249,0.98) 0%, rgba(245,241,232,0.99) 100%) !important;
    border-right: 1px solid rgba(42,125,225,0.12) !important;
}

section[data-testid="stSidebar"] * {
    color: #4a5568 !important;
}
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h4 {
    color: #1a202c !important;
}

.stApp, .stApp p, .stApp span, .stApp label, .stApp div {
    color: #2d3748 !important;
}

/* ====== ANIMATIONS ====== */
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(24px); }
    to   { opacity: 1; transform: translateY(0); }
}
@keyframes shimmer {
    0%   { background-position: -200% center; }
    100% { background-position: 200% center; }
}
@keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 20px rgba(232,101,26,0.2); }
    50%      { box-shadow: 0 0 40px rgba(232,101,26,0.4); }
}
@keyframes gradient-shift {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes score-reveal {
    from { opacity: 0; transform: scale(0.5); }
    to   { opacity: 1; transform: scale(1); }
}
@keyframes logo-float {
    0%, 100% { transform: translateY(0px) rotate(0deg); }
    25%      { transform: translateY(-4px) rotate(0.5deg); }
    75%      { transform: translateY(-2px) rotate(-0.5deg); }
}
@keyframes orbit-glow {
    0%   { box-shadow: 0 0 20px rgba(42,125,225,0.3), 0 0 40px rgba(232,101,26,0.1); }
    50%  { box-shadow: 0 0 30px rgba(232,101,26,0.3), 0 0 50px rgba(42,125,225,0.1); }
    100% { box-shadow: 0 0 20px rgba(42,125,225,0.3), 0 0 40px rgba(232,101,26,0.1); }
}

/* ====== HEADER ====== */
.klb-header {
    background: linear-gradient(135deg, #E8651A 0%, #D95B15 20%, #1a3a6e 50%, #2A7DE1 80%, #E8651A 100%);
    background-size: 300% 300%;
    animation: gradient-shift 10s ease infinite;
    border-radius: 18px;
    padding: 0;
    margin-bottom: 32px;
    color: #ffffff;
    box-shadow: 0 8px 36px rgba(232,101,26,0.25), 0 0 60px rgba(42,125,225,0.08);
    position: relative;
    overflow: hidden;
    display: flex;
    align-items: center;
}
.klb-header::before {
    content: '';
    position: absolute;
    top: 0; left: -100%; right: -100%; bottom: 0;
    background: linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.04) 50%, transparent 100%);
    animation: shimmer 5s ease-in-out infinite;
}

/* Logo area trong header */
.klb-header-logo {
    flex-shrink: 0;
    padding: 20px 28px;
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
}
.klb-header-logo img {
    width: 80px;
    height: auto;
    filter: drop-shadow(0 4px 12px rgba(0,0,0,0.3));
    animation: logo-float 6s ease-in-out infinite;
    position: relative;
    z-index: 1;
}
.klb-header-logo::after {
    content: '';
    position: absolute;
    width: 68px; height: 68px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 70%);
    animation: orbit-glow 4s ease-in-out infinite;
    z-index: 0;
}

/* Text area trong header */
.klb-header-text {
    padding: 24px 32px 24px 0;
    position: relative;
}
.klb-header-text h1 {
    font-size: 1.7rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.5px;
    text-shadow: 0 2px 10px rgba(0,0,0,0.3);
    color: #ffffff !important;
}
.klb-header-text p {
    font-size: 0.88rem;
    opacity: 0.92;
    margin: 6px 0 0 0;
    font-weight: 400;
    color: #ffffff !important;
}

/* ====== SECTION TITLES ====== */
.section-title {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #E8651A !important;
    border-left: 3px solid #E8651A;
    padding-left: 12px;
    margin: 28px 0 14px 0;
    animation: fadeInUp 0.5s ease-out;
}

/* ====== GLASSMORPHISM CARDS ====== */
.glass-card {
    background: rgba(255,255,255,0.6);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(42,125,225,0.1);
    border-radius: 14px;
    padding: 22px 26px;
    margin-top: 20px;
    transition: all 0.3s ease;
    animation: fadeInUp 0.6s ease-out;
}
.glass-card:hover {
    border-color: rgba(42,125,225,0.3);
    box-shadow: 0 8px 32px rgba(0,0,0,0.08);
    transform: translateY(-2px);
}

/* ====== METRIC CARDS ====== */
.metric-box {
    background: rgba(255,255,255,0.7);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(0,0,0,0.06);
    border-radius: 14px;
    padding: 22px 24px;
    text-align: center;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    animation: score-reveal 0.7s ease-out;
    position: relative;
    overflow: hidden;
}
.metric-box::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 14px 14px 0 0;
}
.metric-box:hover {
    transform: translateY(-4px);
    border-color: rgba(0,0,0,0.12);
    box-shadow: 0 12px 40px rgba(0,0,0,0.1);
}
.metric-box .label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #4a5568 !important;
    margin-bottom: 10px;
}
.metric-box .value {
    font-size: 1.8rem;
    font-weight: 800;
    line-height: 1.1;
}

/* Metric card accent colors */
.metric-green::before  { background: linear-gradient(90deg, #059669, #34d399); }
.metric-teal::before   { background: linear-gradient(90deg, #2A7DE1, #4DA8E8); }
.metric-yellow::before { background: linear-gradient(90deg, #d97706, #fbbf24); }
.metric-orange::before { background: linear-gradient(90deg, #E8651A, #F28C28); }
.metric-red::before    { background: linear-gradient(90deg, #dc2626, #f87171); }

/* Rating colors — tuned to brand */
.color-green  { color: #059669 !important; text-shadow: 0 0 20px rgba(5,150,105,0.1); }
.color-teal   { color: #2A7DE1 !important; text-shadow: 0 0 20px rgba(42,125,225,0.1); }
.color-yellow { color: #d97706 !important; text-shadow: 0 0 20px rgba(217,119,6,0.1); }
.color-orange { color: #E8651A !important; text-shadow: 0 0 20px rgba(232,101,26,0.1); }
.color-red    { color: #dc2626 !important; text-shadow: 0 0 20px rgba(220,38,38,0.1); }

/* ====== STATUS BANNERS ====== */
.status-approve {
    background: rgba(5,150,105,0.1);
    border: 1px solid rgba(5,150,105,0.3);
    color: #059669 !important;
    border-radius: 14px;
    padding: 18px 24px;
    font-weight: 500;
    backdrop-filter: blur(8px);
    animation: fadeInUp 0.8s ease-out;
}
.status-review {
    background: rgba(232,101,26,0.1);
    border: 1px solid rgba(232,101,26,0.3);
    color: #d97706 !important;
    border-radius: 14px;
    padding: 18px 24px;
    font-weight: 500;
    backdrop-filter: blur(8px);
    animation: fadeInUp 0.8s ease-out;
}
.status-reject {
    background: rgba(220,38,38,0.1);
    border: 1px solid rgba(220,38,38,0.3);
    color: #dc2626 !important;
    border-radius: 14px;
    padding: 18px 24px;
    font-weight: 500;
    backdrop-filter: blur(8px);
    animation: fadeInUp 0.8s ease-out;
}
.status-approve *, .status-review *, .status-reject * {
    color: inherit !important;
}

/* ====== SIDEBAR ====== */
.sidebar-info {
    background: rgba(255,255,255,0.6);
    border: 1px solid rgba(42,125,225,0.2);
    border-radius: 12px;
    padding: 16px 18px;
    font-size: 0.82rem;
    line-height: 1.7;
    backdrop-filter: blur(8px);
}

.sidebar-logo-area {
    text-align: center;
    padding: 10px 0 6px 0;
}
.sidebar-logo-area img {
    width: 110px;
    height: auto;
    filter: drop-shadow(0 2px 8px rgba(232,101,26,0.1));
    margin-bottom: 8px;
}
.sidebar-logo-area .branch-name {
    font-size: 0.82rem;
    font-weight: 500;
    color: #4a5568 !important;
    margin-top: 4px;
}

/* Sidebar table */
section[data-testid="stSidebar"] table {
    background: rgba(255,255,255,0.8) !important;
    border-radius: 8px;
}
section[data-testid="stSidebar"] th {
    background: rgba(232,101,26,0.12) !important;
    color: #E8651A !important;
    font-size: 0.75rem;
}
section[data-testid="stSidebar"] td {
    font-size: 0.78rem;
    border-color: rgba(0,0,0,0.04) !important;
}

/* ====== INFO STRIP ====== */
.info-strip {
    background: rgba(255,255,255,0.6);
    border: 1px solid rgba(42,125,225,0.2);
    border-radius: 12px;
    padding: 12px 18px;
    font-size: 0.84rem;
    color: #2d3748 !important;
    margin-top: 10px;
    backdrop-filter: blur(8px);
    transition: all 0.3s ease;
}
.info-strip:hover {
    border-color: rgba(42,125,225,0.3);
}

/* ====== PROGRESS BAR ====== */
.ratio-bar-container {
    background: rgba(0,0,0,0.06);
    border-radius: 8px;
    height: 8px;
    margin-top: 8px;
    overflow: hidden;
}
.ratio-bar-fill {
    height: 100%;
    border-radius: 8px;
    transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
}
.ratio-bar-green  { background: linear-gradient(90deg, #059669, #34d399); }
.ratio-bar-yellow { background: linear-gradient(90deg, #E8651A, #F28C28); }
.ratio-bar-red    { background: linear-gradient(90deg, #dc2626, #f87171); }

/* ====== FORM INPUTS ====== */
div[data-baseweb="input"] input, div[data-baseweb="select"] {
    background: rgba(255,255,255,0.9) !important;
    border: 1px solid rgba(42,125,225,0.2) !important;
    color: #1a202c !important;
    border-radius: 10px !important;
    transition: all 0.3s ease !important;
}
div[data-baseweb="input"] input:focus {
    border-color: #E8651A !important;
    box-shadow: 0 0 0 2px rgba(232,101,26,0.2) !important;
}
div[data-baseweb="select"] > div {
    background: rgba(42,125,225,0.04) !important;
    border: 1px solid rgba(42,125,225,0.12) !important;
    border-radius: 10px !important;
    color: #d8dfe8 !important;
}

/* ====== BUTTON ====== */
div[data-testid="stButton"] button {
    background: linear-gradient(135deg, #E8651A 0%, #D95B15 50%, #c04f10 100%) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 14px 0 !important;
    box-shadow: 0 6px 24px rgba(232,101,26,0.35) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    letter-spacing: 0.3px !important;
    animation: pulse-glow 3s ease-in-out infinite !important;
}
div[data-testid="stButton"] button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(232,101,26,0.5) !important;
}
div[data-testid="stButton"] button:active {
    transform: translateY(0) !important;
}

/* ====== DIVIDER ====== */
hr {
    border-color: rgba(42,125,225,0.08) !important;
}

/* ====== GAUGE CHART ====== */
.gauge-container {
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 10px 0 0 0;
    animation: score-reveal 0.8s ease-out;
}

/* ====== FOOTER ====== */
.footer {
    text-align: center;
    color: #4a5568 !important;
    font-size: 0.75rem;
    margin-top: 48px;
    padding-top: 20px;
    border-top: 1px solid rgba(42,125,225,0.08);
    animation: fadeInUp 1s ease-out;
}
.footer b { color: #7a8aa0 !important; }
.footer-logo {
    width: 40px;
    height: auto;
    margin-bottom: 8px;
    opacity: 0.6;
    filter: grayscale(30%);
}

/* ====== SCROLLBAR ====== */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #080c14; }
::-webkit-scrollbar-thumb { background: rgba(232,101,26,0.25); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(232,101,26,0.45); }

/* ====== MODEL INFO ====== */
.model-info {
    color: #4a5568 !important;
    font-size: 0.78rem;
    margin-top: 14px;
    padding: 12px 16px;
    background: rgba(42,125,225,0.03);
    border-radius: 10px;
    border: 1px solid rgba(42,125,225,0.06);
}
.model-info b { color: #7a8aa0 !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Hàm tạo SVG Gauge Chart
# ============================================================
def tao_gauge_svg(diem: int, mau_hex: str, mau_glow: str) -> str:
    """Tạo SVG gauge arc hiển thị điểm tín dụng 300–900."""
    cx, cy, r = 120, 120, 90
    stroke_w = 14
    pct = max(0, min(100, (diem - 300) / 600 * 100))
    half_circ = math.pi * r
    dash = half_circ * pct / 100
    gap = half_circ - dash

    svg = f"""
    <div class="gauge-container">
    <svg width="260" height="160" viewBox="0 0 260 160">
        <defs>
            <filter id="glow">
                <feGaussianBlur stdDeviation="4" result="blur"/>
                <feMerge>
                    <feMergeNode in="blur"/>
                    <feMergeNode in="SourceGraphic"/>
                </feMerge>
            </filter>
            <linearGradient id="gaugeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%" stop-color="{mau_hex}"/>
                <stop offset="100%" stop-color="{mau_glow}"/>
            </linearGradient>
        </defs>
        <!-- Background arc -->
        <path d="M {cx - r + 10} {cy + 10}
                 A {r} {r} 0 0 1 {cx + r + 10} {cy + 10}"
              fill="none" stroke="rgba(255,255,255,0.05)" stroke-width="{stroke_w}"
              stroke-linecap="round"/>
        <!-- Score arc -->
        <path d="M {cx - r + 10} {cy + 10}
                 A {r} {r} 0 0 1 {cx + r + 10} {cy + 10}"
              fill="none" stroke="url(#gaugeGrad)" stroke-width="{stroke_w}"
              stroke-linecap="round" filter="url(#glow)"
              stroke-dasharray="{dash:.1f} {gap:.1f}"/>
        <!-- Score text -->
        <text x="{cx + 10}" y="{cy - 8}" text-anchor="middle"
              font-family="Inter" font-weight="800" font-size="38"
              fill="{mau_hex}" filter="url(#glow)">{diem}</text>
        <text x="{cx + 10}" y="{cy + 16}" text-anchor="middle"
              font-family="Inter" font-weight="500" font-size="11"
              fill="#6b7280">ĐIỂM TÍN DỤNG</text>
        <!-- Min/Max labels -->
        <text x="18" y="{cy + 30}" font-family="Inter" font-size="10"
              fill="#4b5563">300</text>
        <text x="{cx + r - 8 + 10}" y="{cy + 30}" font-family="Inter" font-size="10"
              fill="#4b5563">900</text>
    </svg>
    </div>
    """
    return svg


# ============================================================
# Sidebar — Logo + Thông tin hệ thống
# ============================================================
with st.sidebar:
    if _LOGO_URI:
        st.markdown(f"""
        <div class="sidebar-logo-area">
            <img src="{_LOGO_URI}" alt="KienlongBank Logo"/>
            <div class="branch-name">Phòng Giao dịch Hải Châu</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("## 🏦 KienlongBank")
        st.markdown("**Phòng Giao dịch Hải Châu**")

    st.divider()

    st.markdown("#### 📊 Thông tin hệ thống")
    ten_hien_thi = ten_mo_hinh.replace('_', ' ').title()
    st.markdown(f"""
    <div class="sidebar-info">
    🤖 <b>Mô hình champion:</b><br>{ten_hien_thi}<br><br>
    🎯 <b>Ngưỡng phê duyệt (PD):</b><br>{nguong_pd:.4f} ({nguong_pd*100:.2f}%)<br><br>
    📐 <b>Thang điểm:</b> 300 – 900
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 🗂️ Hướng dẫn xếp hạng")
    bang = """
| Hạng | Điểm | Mô tả |
|:----:|:----:|:------|
| AAA | ≥ 800 | Xuất sắc |
| AA  | 750-799 | Tốt |
| A   | 700-749 | Khá |
| BBB | 650-699 | Trung bình khá |
| BB  | 600-649 | Trung bình |
| B   | 550-599 | Dưới trung bình |
| CCC | 500-549 | Yếu |
| CC  | 450-499 | Kém |
| C   | 400-449 | Rất kém |
| D   | < 400 | Mất vốn |
"""
    st.markdown(bang)

    st.divider()
    st.caption("🔐 Hệ thống nội bộ — Chỉ dành cho chuyên viên tín dụng được phân quyền.")


# ============================================================
# Header chính — Logo + Tên
# ============================================================
logo_img_tag = f'<img src="{_LOGO_URI}" alt="KLB"/>' if _LOGO_URI else '🏦'
st.markdown(f"""
<div class="klb-header">
    <div class="klb-header-logo">
        {logo_img_tag}
    </div>
    <div class="klb-header-text">
        <h1 style="color: #ffffff !important; margin:0; font-weight:800; text-shadow:0 2px 10px rgba(0,0,0,0.35);">Hệ thống Chấm điểm Tín dụng Khách hàng Cá nhân</h1>
        <p>Ngân hàng TMCP Kiên Long &nbsp;·&nbsp; Phòng Giao dịch Hải Châu</p>
    </div>
</div>
""", unsafe_allow_html=True)


# ============================================================
# Form nhập liệu
# ============================================================

# --- Nhóm 1: Thông tin cá nhân ---
st.markdown('<p class="section-title">👤 NHÓM 1 — Thông tin cá nhân khách hàng</p>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)

with col1:
    tuoi = st.number_input(
        'Tuổi khách hàng',
        min_value=18, max_value=70, step=1, value=32,
        help="Tuổi của khách hàng tại thời điểm nộp hồ sơ (18–70 tuổi)"
    )

with col2:
    thu_nhap = st.number_input(
        'Thu nhập hàng tháng (VND)',
        min_value=0, step=500_000, value=12_000_000, format="%d",
        help="Thu nhập thực nhận hàng tháng sau thuế, bao gồm lương và phụ cấp"
    )

with col3:
    loai_cu_tru = st.selectbox(
        'Tình trạng nhà ở hiện tại',
        options=['Owned', 'Rented', 'Mortgage'],
        format_func=lambda x: {
            'Owned':    '🏠 Nhà sở hữu',
            'Rented':   '🏘️ Nhà thuê',
            'Mortgage': '🏗️ Đang thế chấp'
        }[x],
        help="Tình trạng nhà ở hiện tại của khách hàng"
    )

# --- Nhóm 2: Thông tin khoản vay ---
st.markdown('<p class="section-title">💰 NHÓM 2 — Thông tin khoản vay đề nghị</p>', unsafe_allow_html=True)
col4, col5, col6, col7 = st.columns(4)

with col4:
    so_tien_vay = st.number_input(
        'Số tiền vay (VND)',
        min_value=0, step=5_000_000, value=150_000_000, format="%d",
        help="Tổng số tiền khách hàng đề nghị vay"
    )

with col5:
    ky_han_thang = st.number_input(
        'Kỳ hạn vay (tháng)',
        min_value=3, max_value=360, step=1, value=36,
        help="Thời gian vay từ 3 tháng đến 360 tháng (30 năm)"
    )

with col6:
    muc_dich_vay = st.selectbox(
        'Mục đích vay',
        options=['Home', 'Personal', 'Education', 'Auto'],
        format_func=lambda x: {
            'Home':      '🏠 Mua/Sửa nhà',
            'Personal':  '👤 Tiêu dùng cá nhân',
            'Education': '🎓 Học tập',
            'Auto':      '🚗 Mua xe'
        }[x],
        help="Mục đích sử dụng vốn vay"
    )

with col7:
    loai_khoan_vay = st.selectbox(
        'Loại khoản vay',
        options=['Secured', 'Unsecured'],
        format_func=lambda x: {
            'Secured':   '🔒 Có tài sản đảm bảo',
            'Unsecured': '📋 Tín chấp'
        }[x],
        help="Khoản vay có tài sản thế chấp hay tín chấp"
    )

# Tỷ lệ vay/thu nhập + progress bar
ty_le_vth = (so_tien_vay / thu_nhap) if thu_nhap > 0 else 0
if ty_le_vth < 4:
    mau_vtl, nhan_vtl, bar_class = "🟢", "Trong ngưỡng an toàn", "ratio-bar-green"
elif ty_le_vth < 8:
    mau_vtl, nhan_vtl, bar_class = "🟡", "Cần xem xét", "ratio-bar-yellow"
else:
    mau_vtl, nhan_vtl, bar_class = "🔴", "Vượt ngưỡng khuyến cáo", "ratio-bar-red"

bar_pct = min(100, ty_le_vth / 12 * 100)
st.markdown(f"""
<div class="info-strip">
    {mau_vtl} <b>Tỷ lệ Khoản vay / Thu nhập:</b> {ty_le_vth:.1f}x &nbsp;—&nbsp; {nhan_vtl}
    <div class="ratio-bar-container">
        <div class="ratio-bar-fill {bar_class}" style="width: {bar_pct:.0f}%"></div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- Nhóm 3: Lịch sử tín dụng ---
st.markdown('<p class="section-title">📋 NHÓM 3 — Lịch sử tín dụng</p>', unsafe_allow_html=True)
col8, col9, col10 = st.columns(3)

with col8:
    dpd_trung_binh = st.number_input(
        'Số ngày quá hạn trung bình (DPD)',
        min_value=0, max_value=365, step=1, value=0,
        help="Trung bình số ngày chậm trả trong các kỳ quá hạn (Days Past Due)"
    )

with col9:
    ty_le_qua_han = st.slider(
        'Tỷ lệ kỳ quá hạn (%)',
        min_value=0, max_value=100, value=0,
        help="Phần trăm số kỳ trả nợ bị trễ hạn trên tổng kỳ"
    )

with col10:
    ty_le_su_dung_han_muc = st.slider(
        'Tỷ lệ sử dụng hạn mức tín dụng (%)',
        min_value=0, max_value=100, value=30,
        help="Mức độ sử dụng hạn mức thẻ tín dụng/thấu chi hiện tại"
    )

so_tai_khoan_mo = st.number_input(
    'Số tài khoản vay đang hoạt động',
    min_value=0, max_value=15, step=1, value=1,
    help="Tổng số khoản vay đang trong thời gian trả nợ (không tính khoản vay này)"
)


# ============================================================
# Nút chấm điểm
# ============================================================
st.markdown("---")
col_btn, _ = st.columns([1, 2])
with col_btn:
    chay = st.button('🔍 Chấm điểm Tín dụng', type='primary', use_container_width=True)

if chay:
    with st.spinner('🔄 Đang phân tích hồ sơ và tính điểm tín dụng...'):
        pd_val, diem, hang, mo_ta_hang, khuyen_nghi, nguong, ten = du_doan(
            tuoi, thu_nhap, so_tien_vay, ky_han_thang,
            dpd_trung_binh, ty_le_qua_han, ty_le_su_dung_han_muc,
            so_tai_khoan_mo, loai_cu_tru, muc_dich_vay, loai_khoan_vay,
        )

    # --- Xác định màu theo xếp hạng ---
    _mau_hang = {
        'AAA': ('color-green',  'metric-green',  '#34d399', '#6ee7b7'),
        'AA' : ('color-green',  'metric-green',  '#34d399', '#6ee7b7'),
        'A'  : ('color-teal',   'metric-teal',   '#4DA8E8', '#79C0F0'),
        'BBB': ('color-teal',   'metric-teal',   '#4DA8E8', '#79C0F0'),
        'BB' : ('color-yellow', 'metric-yellow', '#fbbf24', '#fde68a'),
        'B'  : ('color-yellow', 'metric-yellow', '#fbbf24', '#fde68a'),
        'CCC': ('color-orange', 'metric-orange', '#F28C28', '#F8A855'),
        'CC' : ('color-orange', 'metric-orange', '#F28C28', '#F8A855'),
        'C'  : ('color-red',    'metric-red',    '#f87171', '#fca5a5'),
        'D'  : ('color-red',    'metric-red',    '#f87171', '#fca5a5'),
    }
    mau, metric_cls, mau_hex, mau_glow = _mau_hang.get(hang, ('color-red', 'metric-red', '#f87171', '#fca5a5'))
    icon_hang = '🟢' if hang in ('AAA','AA','A') else ('🟡' if hang in ('BBB','BB','B') else '🔴')

    # --- Gauge Chart ---
    st.markdown("### 📊 Kết quả chấm điểm")
    st.markdown(tao_gauge_svg(diem, mau_hex, mau_glow), unsafe_allow_html=True)

    # --- Metric cards ---
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.markdown(f"""
        <div class="metric-box {metric_cls}">
            <div class="label">Xác suất vỡ nợ (PD)</div>
            <div class="value {mau}">{pd_val*100:.2f}%</div>
        </div>""", unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-box {metric_cls}">
            <div class="label">Điểm tín dụng</div>
            <div class="value {mau}">{diem}</div>
        </div>""", unsafe_allow_html=True)

    with m3:
        st.markdown(f"""
        <div class="metric-box {metric_cls}">
            <div class="label">Xếp hạng nội bộ</div>
            <div class="value {mau}">{icon_hang} {hang}</div>
        </div>""", unsafe_allow_html=True)

    with m4:
        icon_kn = '✅' if khuyen_nghi == 'PHÊ DUYỆT' else '⚠️'
        kn_color = '#34d399' if khuyen_nghi == 'PHÊ DUYỆT' else '#f87171'
        st.markdown(f"""
        <div class="metric-box {metric_cls}">
            <div class="label">Khuyến nghị</div>
            <div class="value" style="font-size:1.1rem;color:{kn_color} !important;text-shadow:0 0 20px {kn_color}40;">{icon_kn} {khuyen_nghi}</div>
        </div>""", unsafe_allow_html=True)

    # --- Mô tả xếp hạng & khuyến nghị ---
    st.markdown("<br>", unsafe_allow_html=True)
    if hang in ('AAA', 'AA', 'A'):
        st.markdown(f"""
        <div class="status-approve">
            ✅ <b>{hang} — {mo_ta_hang}</b><br>
            Hồ sơ đủ điều kiện phê duyệt theo chính sách tín dụng thông thường.
            Có thể xử lý theo quy trình tiêu chuẩn, ưu tiên thẩm định nhanh.
        </div>""", unsafe_allow_html=True)
    elif hang in ('BBB', 'BB', 'B'):
        st.markdown(f"""
        <div class="status-review">
            ⚠️ <b>{hang} — {mo_ta_hang}</b><br>
            Hồ sơ cần thẩm định bổ sung: xác minh thu nhập, tài sản đảm bảo,
            và đánh giá lịch sử tín dụng chi tiết tại CIC trước khi trình duyệt.
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="status-reject">
            🚫 <b>{hang} — {mo_ta_hang}</b><br>
            Hồ sơ có rủi ro tín dụng cao. Cần trình cấp phê duyệt đặc biệt hoặc
            từ chối theo chính sách. Thông báo lý do từ chối cho khách hàng theo quy định.
        </div>""", unsafe_allow_html=True)

    # --- Thông tin mô hình ---
    ten_hien_thi = ten.replace('_', ' ').title()
    st.markdown(
        f'<div class="model-info">'
        f'🤖 Mô hình: <b>{ten_hien_thi}</b> &nbsp;|&nbsp; '
        f'🎯 Ngưỡng PD: <b>{nguong:.4f}</b> &nbsp;|&nbsp; '
        f'📅 Thời điểm: <b>26/03/2026</b>'
        f'</div>',
        unsafe_allow_html=True
    )

# ============================================================
# Footer — với logo nhỏ
# ============================================================
footer_logo = f'<img class="footer-logo" src="{_LOGO_URI}" alt="KLB"/><br>' if _LOGO_URI else ''
st.markdown(f"""
<div class="footer">
    {footer_logo}
    <b>Ngân hàng TMCP Kiên Long</b> &nbsp;·&nbsp; Phòng Giao dịch Hải Châu<br>
    Hệ thống chấm điểm tín dụng nội bộ — Chỉ dành cho cán bộ tín dụng được phân quyền.<br>
    Kết quả chấm điểm có tính chất tham khảo và phải được phê duyệt theo thẩm quyền quy định.
</div>
""", unsafe_allow_html=True)
