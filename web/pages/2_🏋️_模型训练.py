import streamlit as st
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared import *

st.set_page_config(page_title="模型训练", page_icon="🏋️", layout="wide")

init_session_state()
ensure_page_isolation("model_training")

st.header("🏋️ 模型训练")
if st.session_state.datasets is None:
    st.warning("请先在「数据管理」页面加载或上传数据。")
else:
    datasets = st.session_state.datasets
    target_id = st.session_state.target_id or "default"
    device = get_device(config["training"]["device"])

    st.subheader("训练配置")
    col1, col2 = st.columns([1, 2])
    with col1:
        model_names = st.multiselect(
            "选择要训练的模型",
            ["mlp", "rf", "gcn", "gin", "cliff_aware"],
            default=["mlp", "rf", "cliff_aware"],
            key="train_models",
            format_func=lambda x: {
                "mlp": "ECFP + MLP",
                "rf": "Random Forest",
                "gcn": "GCN",
                "gin": "GIN",
                "cliff_aware": "Cliff-Aware (本文模型)",
            }.get(x, x),
        )
        epochs = st.number_input("训练轮数", min_value=10, max_value=500, value=100, key="train_epochs")
        patience = st.number_input("早停耐心值", min_value=5, max_value=50, value=25, key="train_patience")
        batch_size = st.number_input("批大小", min_value=8, max_value=256, value=32, key="train_batch")
    with col2:
        st.markdown("**模型说明**")
        model_desc = {
            "mlp": "ECFP指纹 + 多层感知机，传统基线方法",
            "rf": "ECFP指纹 + 随机森林，经典机器学习方法",
            "gcn": "图卷积网络，基于分子图结构",
            "gin": "图同构网络，更强的图表达能力",
            "cliff_aware": "双分支融合 + 三元组损失，专为活性断崖设计",
        }
        for mn in model_names:
            st.markdown(f"- **{mn}**: {model_desc.get(mn, '')}")
        st.info("💡 活性值已自动转换为 pIC50 对数尺度，有利于模型训练收敛。")

    if st.button("🚀 开始训练", key="start_training", type="primary", use_container_width=True):
        if not model_names:
            st.error("请至少选择一个模型")
        else:
            set_seed(config["project"]["seed"])
            train_loader = DataLoader(
                datasets["train"], batch_size=batch_size,
                shuffle=True, collate_fn=collate_mol_graphs, num_workers=0,
            )
            val_loader = DataLoader(
                datasets["val"], batch_size=batch_size,
                shuffle=False, collate_fn=collate_mol_graphs, num_workers=0,
            )
            test_loader = DataLoader(
                datasets["test"], batch_size=batch_size,
                shuffle=False, collate_fn=collate_mol_graphs, num_workers=0,
            )

            total_models = len(model_names)
            progress_bar = st.progress(0)
            status_text = st.empty()

            for idx, model_name in enumerate(model_names):
                status_text.text(f"正在训练: {model_name} ({idx+1}/{total_models})...")
                try:
                    result = train_single_model(
                        model_name, datasets, train_loader, val_loader, test_loader,
                        device, target_id, epochs, patience, batch_size,
                    )
                    st.session_state.training_results[model_name] = result
                    st.success(f"✅ {model_name} 训练完成！")
                except Exception as e:
                    st.error(f"❌ {model_name} 训练失败: {str(e)}")
                progress_bar.progress((idx + 1) / total_models)

            status_text.text("所有模型训练完成！")
            progress_bar.empty()
            st.session_state.training_done = True
            st.rerun()

    if not st.session_state.training_done:
        st.info("👆 请配置训练参数后点击「开始训练」，训练完成后将在此展示结果。")
    elif not st.session_state.training_results:
        st.info("暂无训练结果，请先训练模型。")
    else:
        st.markdown("---")
        st.subheader("训练结果")
        results = st.session_state.training_results

        metrics_rows = []
        for mn, res in results.items():
            if "metrics" in res:
                row = {"模型": mn}
                row.update(res["metrics"])
                metrics_rows.append(row)
        if metrics_rows:
            metrics_df = pd.DataFrame(metrics_rows)
            display_cols = ["模型", "rmse", "mae", "r2"]
            if "rmse_cliff" in metrics_df.columns:
                display_cols += ["rmse_cliff", "mae_cliff", "r2_cliff"]
            display_cols = [c for c in display_cols if c in metrics_df.columns]
            st.dataframe(
                metrics_df[display_cols].style.highlight_min(
                    subset=[c for c in display_cols if c != "模型" and c != "r2" and "r2" not in c],
                    axis=0, props="background-color: lightgreen"
                ).highlight_max(
                    subset=[c for c in display_cols if c == "r2" or c == "r2_cliff"],
                    axis=0, props="background-color: lightgreen"
                ),
                use_container_width=True,
            )

            tab_compare, tab_curve, tab_scatter, tab_error = st.tabs(
                ["📊 模型对比", "📈 训练曲线", "🔵 预测散点图", "📉 误差分布"]
            )

            with tab_compare:
                metric_options = [c for c in metrics_df.columns if c != "模型"]
                selected_metric = st.selectbox("选择指标", metric_options, key="compare_metric")
                fig = px.bar(metrics_df, x="模型", y=selected_metric, title=f"模型{selected_metric}对比",
                             color="模型", color_discrete_sequence=px.colors.qualitative.Set2)
                fig.update_layout(height=450)
                render_plotly(fig, key="model_compare_bar", height=480)

            with tab_curve:
                model_with_history = [mn for mn, res in results.items() if "history" in res and res["history"]]
                if model_with_history:
                    sel_model = st.selectbox("选择模型查看训练曲线", model_with_history, key="curve_model")
                    history = results[sel_model]["history"]
                    if "train_losses" in history and "val_losses" in history:
                        h_df = pd.DataFrame({
                            "Epoch": list(range(1, len(history["train_losses"]) + 1)),
                            "训练损失": history["train_losses"],
                            "验证损失": history["val_losses"],
                        })
                        fig_curve = px.line(h_df, x="Epoch", y=["训练损失", "验证损失"],
                                            title=f"{sel_model} 训练曲线",
                                            color_discrete_map={"训练损失": "#636EFA", "验证损失": "#EF553B"})
                        fig_curve.add_vline(x=history.get("best_epoch", 0), line_dash="dash", line_color="green",
                                            annotation_text=f"Best: Epoch {history.get('best_epoch', '?')}")
                        fig_curve.update_layout(height=450)
                        render_plotly(fig_curve, key="training_curve", height=480)
                else:
                    st.info("无训练曲线数据。")

            with tab_scatter:
                model_with_pred = [mn for mn, res in results.items() if "predictions" in res]
                if model_with_pred:
                    sel_pred_model = st.selectbox("选择模型", model_with_pred, key="scatter_pred_model")
                    pred_res = results[sel_pred_model]["predictions"]
                    pred_df = pd.DataFrame({
                        "真实值 (pIC50)": pred_res["targets"],
                        "预测值 (pIC50)": pred_res["predictions"],
                    })
                    if "cliff_labels" in pred_res and pred_res["cliff_labels"] is not None:
                        pred_df["类型"] = ["断崖" if c == 1 else "非断崖" for c in pred_res["cliff_labels"]]
                        fig_scatter = px.scatter(pred_df, x="真实值 (pIC50)", y="预测值 (pIC50)", color="类型",
                                                 title=f"{sel_pred_model} 预测 vs 真实",
                                                 color_discrete_map={"断崖": "#FF4136", "非断崖": "#0074D9"},
                                                 opacity=0.7)
                    else:
                        fig_scatter = px.scatter(pred_df, x="真实值 (pIC50)", y="预测值 (pIC50)",
                                                 title=f"{sel_pred_model} 预测 vs 真实", opacity=0.7)
                    min_val = min(pred_df["真实值 (pIC50)"].min(), pred_df["预测值 (pIC50)"].min())
                    max_val = max(pred_df["真实值 (pIC50)"].max(), pred_df["预测值 (pIC50)"].max())
                    fig_scatter.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val],
                                                      mode="lines", name="理想线", line=dict(dash="dash", color="black")))
                    fig_scatter.update_layout(height=500)
                    render_plotly(fig_scatter, key="pred_scatter", height=530)

            with tab_error:
                model_with_pred = [mn for mn, res in results.items() if "predictions" in res]
                if model_with_pred:
                    sel_pred_model2 = st.selectbox("选择模型", model_with_pred, key="error_pred_model")
                    pred_res2 = results[sel_pred_model2]["predictions"]
                    err_df = pd.DataFrame({
                        "误差 (pIC50)": pred_res2["predictions"] - pred_res2["targets"],
                    })
                    if "cliff_labels" in pred_res2 and pred_res2["cliff_labels"] is not None:
                        err_df["类型"] = ["断崖" if c == 1 else "非断崖" for c in pred_res2["cliff_labels"]]
                        fig_err = px.histogram(err_df, x="误差 (pIC50)", color="类型", nbins=40,
                                               title=f"{sel_pred_model2} 误差分布",
                                               color_discrete_map={"断崖": "#FF4136", "非断崖": "#0074D9"})
                    else:
                        fig_err = px.histogram(err_df, x="误差 (pIC50)", nbins=40,
                                               title=f"{sel_pred_model2} 误差分布")
                    fig_err.update_layout(height=450)
                    render_plotly(fig_err, key="pred_error_dist", height=480)
