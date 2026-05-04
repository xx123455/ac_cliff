import streamlit as st
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared import *

st.set_page_config(page_title="消融实验", page_icon="🔬", layout="wide")

init_session_state()
ensure_page_isolation("ablation")

st.header("🧩 消融实验")
if st.session_state.datasets is None:
    st.warning("请先在「数据管理」页面加载或上传数据。")
else:
    datasets = st.session_state.datasets
    target_id = st.session_state.target_id or "default"
    device = get_device(config["training"]["device"])
    pipeline = st.session_state.pipeline

    st.subheader("消融配置")
    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("""
        消融实验用于分析各模块的贡献：
        - **full_model**: 完整模型（ECFP + GNN + Triplet）
        - **no_triplet**: 去除三元组损失
        - **ecfp_only**: 仅ECFP分支
        - **gnn_only**: 仅GNN分支
        - **no_ecfp**: 去除ECFP分支（GNN + Triplet）
        - **no_gnn**: 去除GNN分支（ECFP + Triplet）
        """)
    with col2:
        st.info("💡 活性值已自动转换为 pIC50 对数尺度")

    ablation_options = [
        {"name": "full_model", "label": "完整模型", "use_ecfp": True, "use_gnn": True, "use_triplet": True},
        {"name": "no_triplet", "label": "去除三元组损失", "use_ecfp": True, "use_gnn": True, "use_triplet": False},
        {"name": "ecfp_only", "label": "仅ECFP分支", "use_ecfp": True, "use_gnn": False, "use_triplet": False},
        {"name": "gnn_only", "label": "仅GNN分支", "use_ecfp": False, "use_gnn": True, "use_triplet": False},
        {"name": "no_ecfp", "label": "去除ECFP分支", "use_ecfp": False, "use_gnn": True, "use_triplet": True},
        {"name": "no_gnn", "label": "去除GNN分支", "use_ecfp": True, "use_gnn": False, "use_triplet": True},
    ]
    selected_ablations = st.multiselect(
        "选择消融配置",
        [a["name"] for a in ablation_options],
        default=[a["name"] for a in ablation_options],
        key="ablation_select",
        format_func=lambda x: next(a["label"] for a in ablation_options if a["name"] == x),
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        ablation_epochs = st.number_input("训练轮数", min_value=10, max_value=500, value=100, key="ablation_epochs")
    with c2:
        ablation_patience = st.number_input("早停耐心值", min_value=5, max_value=50, value=25, key="ablation_patience")
    with c3:
        ablation_batch = st.number_input("批大小", min_value=8, max_value=256, value=32, key="ablation_batch")

    if st.button("🚀 开始消融实验", key="start_ablation", type="primary", use_container_width=True):
        if not selected_ablations:
            st.error("请至少选择一个消融配置")
        else:
            set_seed(config["project"]["seed"])
            train_loader = DataLoader(datasets["train"], batch_size=ablation_batch, shuffle=True,
                                       collate_fn=collate_mol_graphs, num_workers=0)
            val_loader = DataLoader(datasets["val"], batch_size=ablation_batch, shuffle=False,
                                     collate_fn=collate_mol_graphs, num_workers=0)
            test_loader = DataLoader(datasets["test"], batch_size=ablation_batch, shuffle=False,
                                      collate_fn=collate_mol_graphs, num_workers=0)

            ablation_results = {}
            progress_bar = st.progress(0)
            status_text = st.empty()

            for idx, abl_name in enumerate(selected_ablations):
                abl_cfg = next(a for a in ablation_options if a["name"] == abl_name)
                status_text.text(f"消融实验: {abl_cfg['label']} ({idx+1}/{len(selected_ablations)})...")
                try:
                    cfg = config["models"]["cliff_aware"]
                    if abl_cfg["use_ecfp"] and abl_cfg["use_gnn"]:
                        model = CliffAwareModel(
                            ecfp_input_dim=config["data"]["ecfp"]["n_bits"],
                            ecfp_hidden_dims=cfg["ecfp_hidden_dims"],
                            gnn_hidden_dim=cfg["gnn_hidden_dim"],
                            gnn_num_layers=cfg["gnn_num_layers"],
                            gnn_type=cfg["gnn_type"],
                            fusion_hidden_dim=cfg["fusion_hidden_dim"],
                            fusion_output_dim=cfg["fusion_output_dim"],
                            dropout=cfg["dropout"],
                        ).to(device)
                    else:
                        model = CliffAwareModelAblation(
                            ecfp_input_dim=config["data"]["ecfp"]["n_bits"],
                            ecfp_hidden_dims=cfg["ecfp_hidden_dims"],
                            gnn_hidden_dim=cfg["gnn_hidden_dim"],
                            gnn_num_layers=cfg["gnn_num_layers"],
                            gnn_type=cfg["gnn_type"],
                            fusion_hidden_dim=cfg["fusion_hidden_dim"],
                            fusion_output_dim=cfg["fusion_output_dim"],
                            dropout=cfg["dropout"],
                            use_ecfp_branch=abl_cfg["use_ecfp"],
                            use_gnn_branch=abl_cfg["use_gnn"],
                        ).to(device)

                    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)
                    loss_fn = CliffAwareLoss(triplet_weight=cfg["triplet_weight"] if abl_cfg["use_triplet"] else 0.0)
                    triplet_loader = None
                    if abl_cfg["use_triplet"]:
                        triplet_dataset = pipeline.build_triplet_dataset(datasets["train"], st.session_state.split_data)
                        if len(triplet_dataset) > 0:
                            triplet_loader = DataLoader(triplet_dataset, batch_size=ablation_batch,
                                                         shuffle=True, collate_fn=collate_triplets, num_workers=0)
                    trainer = CliffAwareTrainer(
                        model, optimizer, loss_fn, device,
                        config["training"]["save_dir"], f"{target_id}_ablation_{abl_name}",
                        triplet_loader=triplet_loader,
                    )
                    history = trainer.fit(train_loader, val_loader, epochs=ablation_epochs, patience=ablation_patience, scheduler=scheduler)
                    pred_result = trainer.predict(test_loader)
                    metrics = compute_all_metrics(pred_result["targets"], pred_result["predictions"],
                                                   pred_result.get("cliff_labels"))
                    ablation_results[abl_name] = {
                        "metrics": metrics, "predictions": pred_result, "history": history, "label": abl_cfg["label"],
                    }
                    st.success(f"✅ {abl_cfg['label']} 完成！")
                except Exception as e:
                    st.error(f"❌ {abl_cfg['label']} 失败: {str(e)}")
                progress_bar.progress((idx + 1) / len(selected_ablations))

            progress_bar.empty()
            status_text.text("消融实验完成！")
            st.session_state["ablation_results"] = ablation_results
            st.session_state.ablation_done = True
            st.rerun()

    if not st.session_state.ablation_done:
        st.info("👆 请配置消融参数后点击「开始消融实验」，实验完成后将在此展示结果。")
    elif not st.session_state.ablation_results:
        st.info("暂无消融实验结果，请先进行消融实验。")
    else:
        st.markdown("---")
        st.subheader("消融实验结果")
        abl_res = st.session_state["ablation_results"]
        abl_rows = []
        for name, res in abl_res.items():
            row = {"配置": res.get("label", name)}
            row.update(res["metrics"])
            abl_rows.append(row)
        if abl_rows:
            abl_df = pd.DataFrame(abl_rows)
            st.dataframe(abl_df.style.highlight_min(
                subset=[c for c in abl_df.columns if c != "配置" and c != "r2" and "r2" not in c],
                axis=0, props="background-color: lightgreen"
            ).highlight_max(
                subset=[c for c in abl_df.columns if c == "r2" or c == "r2_cliff"],
                axis=0, props="background-color: lightgreen"
            ), use_container_width=True)

            tab_abl_compare, tab_abl_curve, tab_abl_scatter = st.tabs(
                ["📊 指标对比", "📈 训练曲线", "🔵 预测散点图"]
            )

            with tab_abl_compare:
                metric_options = [c for c in abl_df.columns if c != "配置"]
                sel_abl_metric = st.selectbox("选择指标对比", metric_options, key="abl_compare_metric")
                fig_abl = px.bar(abl_df, x="配置", y=sel_abl_metric, title=f"消融实验 - {sel_abl_metric}对比",
                                 color="配置", color_discrete_sequence=px.colors.qualitative.Set2)
                fig_abl.update_layout(height=450)
                render_plotly(fig_abl, key="ablation_compare_bar", height=480)

            with tab_abl_curve:
                abl_with_history = [name for name, res in abl_res.items() if "history" in res and res["history"]]
                if abl_with_history:
                    sel_abl_curve = st.selectbox("选择配置", abl_with_history, key="abl_curve_select",
                                                  format_func=lambda x: abl_res[x].get("label", x))
                    history = abl_res[sel_abl_curve]["history"]
                    if "train_losses" in history and "val_losses" in history:
                        h_df = pd.DataFrame({
                            "Epoch": list(range(1, len(history["train_losses"]) + 1)),
                            "训练损失": history["train_losses"],
                            "验证损失": history["val_losses"],
                        })
                        fig_abl_curve = px.line(h_df, x="Epoch", y=["训练损失", "验证损失"],
                                                 title=f"{abl_res[sel_abl_curve].get('label', sel_abl_curve)} 训练曲线",
                                                 color_discrete_map={"训练损失": "#636EFA", "验证损失": "#EF553B"})
                        fig_abl_curve.update_layout(height=450)
                        render_plotly(fig_abl_curve, key="ablation_curve", height=480)
                else:
                    st.info("无训练曲线数据。")

            with tab_abl_scatter:
                abl_with_pred = [name for name, res in abl_res.items() if "predictions" in res]
                if abl_with_pred:
                    sel_abl_pred = st.selectbox("选择配置", abl_with_pred, key="abl_scatter_select",
                                                 format_func=lambda x: abl_res[x].get("label", x))
                    pred_res = abl_res[sel_abl_pred]["predictions"]
                    pred_df = pd.DataFrame({
                        "真实值 (pIC50)": pred_res["targets"],
                        "预测值 (pIC50)": pred_res["predictions"],
                    })
                    if "cliff_labels" in pred_res and pred_res["cliff_labels"] is not None:
                        pred_df["类型"] = ["断崖" if c == 1 else "非断崖" for c in pred_res["cliff_labels"]]
                        fig_abl_scatter = px.scatter(pred_df, x="真实值 (pIC50)", y="预测值 (pIC50)", color="类型",
                                                      title=f"{abl_res[sel_abl_pred].get('label', sel_abl_pred)} 预测 vs 真实",
                                                      color_discrete_map={"断崖": "#FF4136", "非断崖": "#0074D9"}, opacity=0.7)
                    else:
                        fig_abl_scatter = px.scatter(pred_df, x="真实值 (pIC50)", y="预测值 (pIC50)",
                                                      title=f"{abl_res[sel_abl_pred].get('label', sel_abl_pred)} 预测 vs 真实", opacity=0.7)
                    min_val = min(pred_df["真实值 (pIC50)"].min(), pred_df["预测值 (pIC50)"].min())
                    max_val = max(pred_df["真实值 (pIC50)"].max(), pred_df["预测值 (pIC50)"].max())
                    fig_abl_scatter.add_trace(go.Scatter(x=[min_val, max_val], y=[min_val, max_val],
                                                          mode="lines", name="理想线", line=dict(dash="dash", color="black")))
                    fig_abl_scatter.update_layout(height=500)
                    render_plotly(fig_abl_scatter, key="ablation_scatter", height=530)
