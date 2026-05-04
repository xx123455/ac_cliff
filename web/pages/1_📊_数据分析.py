import streamlit as st
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared import *

st.set_page_config(page_title="数据分析", page_icon="📊", layout="wide")

init_session_state()
ensure_page_isolation("data_analysis")

st.header("📊 数据分析")
if st.session_state.split_data is None:
    st.warning("请先在「数据管理」页面加载或上传数据。")
else:
    sd = st.session_state.split_data
    cliff_labels = st.session_state.cliff_labels
    cliff_pairs_df = st.session_state.cliff_pairs_df
    raw_df = st.session_state.raw_df

    st.subheader("📋 数据概览")
    n_train = len(sd["train"]["smiles"])
    n_val = len(sd["val"]["smiles"])
    n_test = len(sd["test"]["smiles"])
    n_total = n_train + n_val + n_test
    n_cliff = int(np.sum(cliff_labels)) if cliff_labels is not None else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("总分子数", n_total)
    col2.metric("训练集", n_train)
    col3.metric("验证集", n_val)
    col4.metric("测试集", n_test)
    col1, col2, col3 = st.columns(3)
    col1.metric("断崖分子数", n_cliff)
    col2.metric("断崖比例", f"{n_cliff/n_total*100:.1f}%")
    col3.metric("断崖对数", len(st.session_state.pipeline.cliff_detector.cliff_pairs) if st.session_state.pipeline else 0)

    tab1, tab2, tab3, tab4 = st.tabs(["📈 活性分布", "⚡ 断崖分析", "🧬 分子描述符", "🔥 相似度热力图"])

    with tab1:
        st.subheader("活性分布")
        all_activities = np.concatenate([
            sd["train"]["activities"],
            sd["val"]["activities"],
            sd["test"]["activities"],
        ])
        all_splits = ["Train"] * len(sd["train"]["activities"]) + \
                     ["Val"] * len(sd["val"]["activities"]) + \
                     ["Test"] * len(sd["test"]["activities"])
        dist_df = pd.DataFrame({"Activity (pIC50)": all_activities, "数据集": all_splits})
        fig = px.histogram(dist_df, x="Activity (pIC50)", color="数据集", marginal="box",
                           title="活性值分布 (pIC50)", nbins=50,
                           color_discrete_map={"Train": "#636EFA", "Val": "#EF553B", "Test": "#00CC96"})
        fig.update_layout(height=450)
        render_plotly(fig, key="activity_dist", height=480)

    with tab2:
        if cliff_labels is not None and n_cliff > 0:
            st.subheader("断崖 vs 非断崖活性分布")
            cliff_df = pd.DataFrame({
                "Activity (pIC50)": all_activities,
                "类型": ["断崖" if c == 1 else "非断崖" for c in cliff_labels],
            })
            fig2 = px.histogram(cliff_df, x="Activity (pIC50)", color="类型", marginal="box",
                                title="断崖与非断崖分子活性分布对比", nbins=50,
                                color_discrete_map={"断崖": "#FF4136", "非断崖": "#0074D9"})
            fig2.update_layout(height=400)
            render_plotly(fig2, key="cliff_activity_dist", height=430)

            st.subheader("各数据集断崖分布")
            split_cliff_data = []
            for split_name in ["train", "val", "test"]:
                n = len(sd[split_name]["smiles"])
                cl = sd[split_name]["cliff_labels"]
                n_c = sum(cl) if cl else 0
                split_cliff_data.append({"数据集": split_name.capitalize(), "总数": n, "断崖数": n_c, "非断崖数": n - n_c})
            sc_df = pd.DataFrame(split_cliff_data)
            fig_split = make_subplots(rows=1, cols=2, subplot_titles=["断崖/非断崖数量", "断崖比例(%)"])
            fig_split.add_trace(go.Bar(x=sc_df["数据集"], y=sc_df["断崖数"], name="断崖", marker_color="#FF4136"), row=1, col=1)
            fig_split.add_trace(go.Bar(x=sc_df["数据集"], y=sc_df["非断崖数"], name="非断崖", marker_color="#0074D9"), row=1, col=1)
            fig_split.add_trace(go.Bar(x=sc_df["数据集"], y=sc_df["断崖数"]/sc_df["总数"]*100, name="断崖比例(%)", marker_color="#FF851B", showlegend=False), row=1, col=2)
            fig_split.update_yaxes(title_text="数量", row=1, col=1)
            fig_split.update_yaxes(title_text="比例(%)", row=1, col=2)
            fig_split.update_layout(height=400)
            render_plotly(fig_split, key="split_cliff_dist", height=430)

            if cliff_pairs_df is not None and len(cliff_pairs_df) > 0:
                st.subheader("活性断崖对分析")
                with st.expander("断崖对数据表"):
                    st.dataframe(cliff_pairs_df.head(50), use_container_width=True)
                col1, col2 = st.columns(2)
                with col1:
                    fig3 = px.scatter(
                        cliff_pairs_df, x="similarity", y="activity_diff",
                        title="断崖对：结构相似度 vs 活性差异",
                        labels={"similarity": "Tanimoto相似度", "activity_diff": "活性差异(pIC50)"},
                        color="activity_diff", color_continuous_scale="Reds",
                    )
                    render_plotly(fig3, key="cliff_pair_scatter", height=430)
                with col2:
                    fig4 = px.histogram(cliff_pairs_df, x="similarity", nbins=30,
                                        title="断崖对结构相似度分布",
                                        labels={"similarity": "Tanimoto相似度"},
                                        color_discrete_sequence=["#636EFA"])
                    render_plotly(fig4, key="cliff_pair_sim_hist", height=430)
        else:
            st.info("未检测到活性断崖分子。")

    with tab3:
        if raw_df is not None and len(raw_df) > 0:
            st.subheader("分子描述符统计")
            mol_feats = []
            sample_smiles = raw_df["smiles_std"].tolist()[:200]
            for s in sample_smiles:
                mf = compute_molecular_features(s)
                if mf:
                    mol_feats.append(mf)
            if mol_feats:
                mf_df = pd.DataFrame(mol_feats)
                selected_feats = ["mw", "logp", "tpsa", "hba", "hbd", "rotatable_bonds"]
                available = [f for f in selected_feats if f in mf_df.columns]
                if available:
                    feat_labels = {"mw": "分子量", "logp": "LogP", "tpsa": "TPSA",
                                   "hba": "HBA", "hbd": "HBD", "rotatable_bonds": "可旋转键"}
                    n_feats = len(available)
                    n_rows = (n_feats + 2) // 3
                    fig5 = make_subplots(rows=n_rows, cols=3,
                                         subplot_titles=[feat_labels.get(f, f) for f in available])
                    for i, feat in enumerate(available):
                        r, c_idx = i // 3 + 1, i % 3 + 1
                        fig5.add_trace(go.Histogram(x=mf_df[feat], name=feat_labels.get(feat, feat),
                                                     showlegend=False, marker_color=px.colors.qualitative.Set2[i % 8]), row=r, col=c_idx)
                    fig5.update_layout(height=300 * n_rows, title_text="分子描述符分布（采样200个分子）")
                    render_plotly(fig5, key="mol_desc_hist", height=300 * n_rows + 50)
            else:
                st.info("无法计算分子描述符。")
        else:
            st.info("暂无数据。")

    with tab4:
        st.subheader("分子结构相似度热力图")
        sample_n = min(50, n_total)
        all_smiles = sd["train"]["smiles"] + sd["val"]["smiles"] + sd["test"]["smiles"]
        sample_smiles = all_smiles[:sample_n]
        sample_ecfps = [compute_ecfp(s, config["data"]["ecfp"]["radius"], config["data"]["ecfp"]["n_bits"]) for s in sample_smiles]
        valid_mask = [e is not None for e in sample_ecfps]
        valid_ecfps = [e for e, m in zip(sample_ecfps, valid_mask) if m]
        if len(valid_ecfps) > 2:
            n_show = min(30, len(valid_ecfps))
            sim_matrix = np.zeros((n_show, n_show))
            for i in range(n_show):
                for j in range(n_show):
                    sim_matrix[i, j] = tanimoto_similarity(valid_ecfps[i], valid_ecfps[j])
            fig6 = px.imshow(sim_matrix, title=f"分子间Tanimoto相似度（前{n_show}个分子）",
                             color_continuous_scale="Blues", x=[f"M{i}" for i in range(n_show)],
                             y=[f"M{i}" for i in range(n_show)])
            fig6.update_layout(height=600)
            render_plotly(fig6, key="similarity_heatmap", height=630)
