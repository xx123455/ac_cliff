import streamlit as st
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared import *

st.set_page_config(page_title="数据管理", page_icon="📂", layout="wide")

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
</style>
""", unsafe_allow_html=True)

init_session_state()
ensure_page_isolation("data_management")

st.header("📂 数据管理")
tab_upload, tab_moleculeace = st.tabs(["📤 上传数据", "🧬 MoleculeACE数据"])

with tab_upload:
    st.subheader("上传CSV数据文件")
    st.markdown("""
    **CSV格式要求：**
    - 必须包含 **SMILES** 列（分子结构）
    - 必须包含 **活性值** 列（如 activity / pchembl_value / IC50 等）
    - 建议包含列名：`smiles` 和 `activity`
    """)
    uploaded_file = st.file_uploader("选择CSV文件", type=["csv"], key="csv_upload")
    if uploaded_file is not None:
        df, error = process_uploaded_csv(uploaded_file)
        if error:
            st.error(error)
        else:
            st.success(f"文件解析成功，共 {len(df)} 条数据")
            with st.expander("预览数据"):
                st.dataframe(df.head(20), use_container_width=True)
                col1, col2 = st.columns(2)
                col1.metric("分子数", len(df))
                col2.metric("活性范围", f"{df['exp_mean [nM]'].min():.2f} ~ {df['exp_mean [nM]'].max():.2f} nM")
            if st.button("🚀 处理上传数据", key="process_upload", use_container_width=True):
                success = run_pipeline_from_df(df, target_id="uploaded_data")
                if success:
                    st.success("数据处理完成！请在左侧导航栏点击「数据分析」查看结果。")

with tab_moleculeace:
    st.subheader("选择MoleculeACE靶点数据")
    st.markdown("从MoleculeACE数据库中选择靶点，系统将自动加载并处理数据。")
    target_id = st.selectbox("选择靶点", config["data"]["targets"], key="mace_target")
    raw_dir = config["data"]["raw_dir"]
    csv_path = os.path.join(raw_dir, f"{target_id}.csv")
    has_local = os.path.exists(csv_path)
    if has_local:
        st.info(f"✅ 已找到本地数据文件: {target_id}.csv")
    else:
        st.warning(f"⚠️ 未找到本地数据文件 {target_id}.csv，将尝试从MoleculeACE包加载")
    if st.button("🚀 加载MoleculeACE数据", key="load_mace", use_container_width=True):
        success = run_pipeline_from_target(target_id)
        if success:
            st.success("数据加载完成！请在左侧导航栏点击「数据分析」查看结果。")

if st.session_state.split_data is not None:
    st.markdown("---")
    st.subheader("当前已加载数据")
    sd = st.session_state.split_data
    col1, col2, col3, col4 = st.columns(4)
    n_train = len(sd["train"]["smiles"])
    n_val = len(sd["val"]["smiles"])
    n_test = len(sd["test"]["smiles"])
    col1.metric("训练集", n_train)
    col2.metric("验证集", n_val)
    col3.metric("测试集", n_test)
    col4.metric("总计", n_train + n_val + n_test)
    if st.button("🗑️ 清除当前数据", key="clear_data"):
        for k in ["pipeline", "split_data", "cliff_labels", "cliff_pairs_df", "datasets", "raw_df"]:
            st.session_state[k] = None
        reset_results_on_data_change()
        st.rerun()
