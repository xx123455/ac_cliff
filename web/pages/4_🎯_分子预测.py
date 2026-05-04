import streamlit as st
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared import *

st.set_page_config(page_title="分子预测", page_icon="🎯", layout="wide")

init_session_state()
ensure_page_isolation("prediction")

st.header("🎯 分子活性预测")

available_models = list(st.session_state.training_results.keys()) if st.session_state.training_results else []
if not available_models:
    st.warning("请先在「模型训练」页面训练模型。")
else:
    st.markdown("输入分子SMILES，使用训练好的模型预测其活性值（pIC50）。")
    col1, col2 = st.columns([2, 1])
    with col1:
        smiles_input = st.text_area("输入SMILES（每行一个）", value="CC(=O)Oc1ccccc1C(=O)O", key="pred_smiles", height=120)
    with col2:
        sel_pred_model = st.selectbox("选择模型", available_models, key="pred_model_select",
                                       format_func=lambda x: {
                                           "mlp": "ECFP + MLP",
                                           "rf": "Random Forest",
                                           "gcn": "GCN",
                                           "gin": "GIN",
                                           "cliff_aware": "Cliff-Aware",
                                       }.get(x, x))
        st.info("💡 预测结果为 pIC50 值（对数尺度），值越大表示活性越强。\npIC50 = 9 - log₁₀(IC₅₀[nM])")

    if st.button("🔮 预测", key="predict_btn", type="primary", use_container_width=True):
        smiles_list = [s.strip() for s in smiles_input.strip().split("\n") if s.strip()]
        if not smiles_list:
            st.error("请输入至少一个SMILES")
        else:
            device_str = config["training"]["device"]
            results = []
            progress = st.progress(0)
            for i, smi in enumerate(smiles_list):
                pred_pIC50, err = predict_single_smiles(smi, sel_pred_model, device_str)
                if pred_pIC50 is not None:
                    std_smi = standardize_smiles(smi) or smi
                    pred_nM = pIC50_to_nM(np.array([pred_pIC50]))[0]
                    results.append({
                        "SMILES": smi,
                        "标准化SMILES": std_smi,
                        "预测pIC50": f"{pred_pIC50:.3f}",
                        "预测IC50(nM)": f"{pred_nM:.2f}",
                    })
                else:
                    results.append({
                        "SMILES": smi,
                        "标准化SMILES": standardize_smiles(smi) or "标准化失败",
                        "预测pIC50": f"失败: {err}",
                        "预测IC50(nM)": "N/A",
                    })
                progress.progress((i + 1) / len(smiles_list))
            progress.empty()

            if results:
                st.dataframe(pd.DataFrame(results), use_container_width=True)
