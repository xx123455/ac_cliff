import streamlit as st
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared import *

st.set_page_config(page_title="系统设置", page_icon="⚙️", layout="wide")

init_session_state()
ensure_page_isolation("settings")

st.header("⚙️ 系统设置")
st.subheader("断崖检测参数")
col1, col2 = st.columns(2)
with col1:
    sim_thresh = st.number_input("相似度阈值", min_value=0.0, max_value=1.0,
                                  value=float(config["data"]["cliff"]["similarity_threshold"]),
                                  step=0.05, key="sim_thresh")
with col2:
    pot_thresh = st.number_input("活性差异阈值(nM)", min_value=1, max_value=1000,
                                  value=int(config["data"]["cliff"]["potency_diff_threshold"]),
                                  key="pot_thresh")
cliff_method = st.selectbox("断崖检测方法", ["similarity", "mmp"],
                             index=0 if config["data"]["cliff"]["method"] == "similarity" else 1,
                             key="cliff_method")

st.subheader("数据划分参数")
col1, col2, col3 = st.columns(3)
with col1:
    train_ratio = st.number_input("训练集比例", min_value=0.5, max_value=0.9,
                                   value=float(config["data"]["split"]["train_ratio"]), step=0.05, key="train_ratio")
with col2:
    val_ratio = st.number_input("验证集比例", min_value=0.05, max_value=0.3,
                                 value=float(config["data"]["split"]["val_ratio"]), step=0.05, key="val_ratio")
with col3:
    split_method = st.selectbox("划分方法", ["scaffold", "random", "stratified"],
                                 index=["scaffold", "random", "stratified"].index(config["data"]["split"]["method"]),
                                 key="split_method")

st.subheader("ECFP参数")
col1, col2 = st.columns(2)
with col1:
    ecfp_radius = st.number_input("半径", min_value=1, max_value=4,
                                   value=int(config["data"]["ecfp"]["radius"]), key="ecfp_radius")
with col2:
    ecfp_nbits = st.selectbox("位数", [1024, 2048, 4096],
                               index=[1024, 2048, 4096].index(config["data"]["ecfp"]["n_bits"]), key="ecfp_nbits")

if st.button("💾 保存设置", key="save_settings", type="primary"):
    config["data"]["cliff"]["similarity_threshold"] = sim_thresh
    config["data"]["cliff"]["potency_diff_threshold"] = pot_thresh
    config["data"]["cliff"]["method"] = cliff_method
    config["data"]["split"]["train_ratio"] = train_ratio
    config["data"]["split"]["val_ratio"] = val_ratio
    config["data"]["split"]["method"] = split_method
    config["data"]["ecfp"]["radius"] = ecfp_radius
    config["data"]["ecfp"]["n_bits"] = ecfp_nbits
    st.success("设置已保存！下次加载数据时将使用新参数。")

st.subheader("运行环境")
col1, col2 = st.columns(2)
col1.metric("PyTorch版本", torch.__version__)
col2.metric("设备", str(get_device(config["training"]["device"])))
if torch.cuda.is_available():
    st.info(f"GPU: {torch.cuda.get_device_name(0)}")
