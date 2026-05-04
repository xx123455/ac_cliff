import streamlit as st
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared import *

st.set_page_config(page_title="分子活性断崖预测系统", page_icon="🧬", layout="wide")

st.markdown("""
<style>
    [data-testid="stSidebar"] {
        min-width: 220px !important;
        max-width: 280px !important;
    }
    [data-testid="stSidebarNav"] span {
        font-size: 0.95rem;
    }
    [data-testid="stSidebarNav"] button {
        padding: 0.5rem 0.75rem;
        border-radius: 0.5rem;
        transition: background-color 0.2s;
    }
    [data-testid="stSidebarNav"] button:hover {
        background-color: rgba(151, 166, 195, 0.15);
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    h1 { margin-bottom: 0.5rem !important; }
    h2 { margin-top: 1rem !important; margin-bottom: 0.5rem !important; }
    h3 { margin-top: 0.75rem !important; }
    .stMetric { background-color: #f8f9fa; border-radius: 0.5rem; padding: 0.75rem; }
    div[data-testid="stMetricValue"] { font-size: 1.5rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 0.5rem; }
    .stTabs [data-baseweb="tab"] { padding: 0.5rem 1.25rem; border-radius: 0.5rem 0.5rem 0 0; }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1rem;
    }
    [data-testid="stSidebar"] + div {
        flex: 1;
        min-width: 0;
    }
    [data-testid="stSidebarNav"] > ul > li:first-child {
        display: none;
    }
    [data-testid="stSidebarNav"] > ul > li:nth-child(2) a {
        font-weight: 600;
    }
    [data-testid="stSidebarNav"]::before {
        content: "🧬 分子活性断崖预测系统";
        display: block;
        padding: 0.75rem 1rem;
        font-size: 1.1rem;
        font-weight: 700;
        color: #1f77b4;
        border-bottom: 1px solid #e0e0e0;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

init_session_state()

st.markdown("""
<div style="text-align: center; padding: 4rem 2rem;">
    <h1 style="font-size: 2.5rem; margin-bottom: 0.5rem;">🧬 分子活性断崖预测系统</h1>
    <p style="font-size: 1.2rem; color: #666; margin-bottom: 2rem;">
        基于深度学习的分子活性断崖感知与预测平台
    </p>
    <p style="font-size: 1rem; color: #888;">
        👈 请从左侧导航栏选择功能模块开始使用
    </p>
</div>
""", unsafe_allow_html=True)
