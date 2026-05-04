import streamlit as st
import streamlit.components.v1 as components
import torch
import pandas as pd
import numpy as np
import os
import sys
import io
import pickle
import tempfile
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.utils.helpers import load_config, set_seed, get_device, ensure_dir
from src.data.featurizer import standardize_smiles, compute_ecfp, compute_molecular_features, tanimoto_similarity
from src.data.dataset_loader import MoleculeACEDataLoader
from src.data.cliff_detector import CliffDetector
from src.data.pipeline import DataPipeline, nM_to_pIC50, pIC50_to_nM
from src.data.dataset import MoleculeDataset, collate_mol_graphs, collate_triplets, DataSplitter
from src.evaluation.metrics import compute_all_metrics
from src.models.baseline import ECFPMLP, RandomForestModel
from src.models.gcn import GCNModel
from src.models.gin import GINModel
from src.models.cliff_aware import CliffAwareModel, CliffAwareModelAblation
from src.training.losses import CliffAwareLoss, RegressionLoss
from src.training.trainer import Trainer, CliffAwareTrainer
from torch.utils.data import DataLoader

__all__ = [
    "st", "torch", "pd", "np", "os", "sys", "io", "pickle", "tempfile",
    "px", "go", "make_subplots",
    "load_config", "set_seed", "get_device", "ensure_dir",
    "standardize_smiles", "compute_ecfp", "compute_molecular_features", "tanimoto_similarity",
    "MoleculeACEDataLoader", "CliffDetector", "DataPipeline",
    "MoleculeDataset", "collate_mol_graphs", "collate_triplets", "DataSplitter",
    "compute_all_metrics",
    "ECFPMLP", "RandomForestModel", "GCNModel", "GINModel",
    "CliffAwareModel", "CliffAwareModelAblation",
    "CliffAwareLoss", "RegressionLoss",
    "Trainer", "CliffAwareTrainer",
    "DataLoader",
    "config",
    "nM_to_pIC50", "pIC50_to_nM",
    "init_session_state", "ensure_page_isolation",
    "render_plotly",
    "smiles_to_graph_data", "predict_single_smiles",
    "reset_results_on_data_change",
    "process_uploaded_csv",
    "run_pipeline_from_df",
    "run_pipeline_from_target",
    "train_single_model",
]

config = load_config()


def render_plotly(fig, key=None, height=450):
    try:
        import plotly.io as pio
        html_str = pio.to_html(fig, full_html=False, include_plotlyjs="cdn", config={"responsive": True})
        components.html(html_str, height=height, key=key)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, key=key)


def smiles_to_graph_data(smiles):
    from rdkit import Chem
    from torch_geometric.data import Data
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    atom_features = []
    for atom in mol.GetAtoms():
        features = [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            atom.GetNumRadicalElectrons(),
            atom.GetIsAromatic(),
            atom.GetHybridization(),
            atom.GetTotalNumHs(),
            atom.IsInRing(),
        ]
        atom_features.append(features)
    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bond_type = bond.GetBondTypeAsDouble()
        is_conjugated = bond.GetIsConjugated()
        is_in_ring = bond.IsInRing()
        edge_index.append([i, j])
        edge_index.append([j, i])
        edge_attr.append([bond_type, is_conjugated, is_in_ring])
        edge_attr.append([bond_type, is_conjugated, is_in_ring])
    x = torch.tensor(atom_features, dtype=torch.float32)
    ei = torch.tensor(edge_index, dtype=torch.long).T if edge_index else torch.zeros((2, 0), dtype=torch.long)
    ea = torch.tensor(edge_attr, dtype=torch.float32) if edge_attr else torch.zeros((0, 3), dtype=torch.float32)
    return Data(x=x, edge_index=ei, edge_attr=ea)


def predict_single_smiles(smiles, model_name, device_str="cpu"):
    std_smi = standardize_smiles(smiles)
    if std_smi is None:
        return None, "SMILES标准化失败"
    ecfp = compute_ecfp(std_smi, config["data"]["ecfp"]["radius"], config["data"]["ecfp"]["n_bits"])
    if ecfp is None:
        return None, "ECFP计算失败"
    device = torch.device(device_str)
    save_dir = config["training"]["save_dir"]
    target_id = st.session_state.get("target_id", "default")

    if model_name == "rf":
        rf_path = os.path.join(save_dir, f"{target_id}_rf_model.pkl")
        if not os.path.exists(rf_path):
            return None, "RF模型文件未找到"
        with open(rf_path, "rb") as f:
            rf_model = pickle.load(f)
        pred_pIC50 = rf_model.predict(np.array([ecfp]))[0]
        return pred_pIC50, None

    elif model_name == "mlp":
        ckpt_path = os.path.join(save_dir, f"{target_id}_mlp_best.pt")
        if not os.path.exists(ckpt_path):
            return None, "MLP模型文件未找到"
        cfg = config["models"]["mlp"]
        model = ECFPMLP(
            input_dim=config["data"]["ecfp"]["n_bits"],
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        ).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        with torch.no_grad():
            ecfp_t = torch.tensor(ecfp, dtype=torch.float32).unsqueeze(0).to(device)
            pred = model(ecfp_t).cpu().item()
        return pred, None

    elif model_name in ["gcn", "gin"]:
        ckpt_path = os.path.join(save_dir, f"{target_id}_{model_name}_best.pt")
        if not os.path.exists(ckpt_path):
            return None, f"{model_name.upper()}模型文件未找到"
        cfg = config["models"].get(model_name, config["models"]["gcn"])
        graph_data = smiles_to_graph_data(std_smi)
        if graph_data is None:
            return None, "分子图构建失败"
        from torch_geometric.data import Batch
        graph_batch = Batch.from_data_list([graph_data]).to(device)
        if model_name == "gcn":
            model = GCNModel(node_dim=8, hidden_dim=cfg["hidden_dim"],
                             num_layers=cfg["num_layers"], dropout=cfg["dropout"]).to(device)
        else:
            model = GINModel(node_dim=8, hidden_dim=cfg["hidden_dim"],
                             num_layers=cfg["num_layers"], dropout=cfg["dropout"]).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        with torch.no_grad():
            pred = model(graph_batch).cpu().item()
        return pred, None

    elif model_name == "cliff_aware":
        ckpt_path = os.path.join(save_dir, f"{target_id}_cliff_aware_best.pt")
        if not os.path.exists(ckpt_path):
            return None, "Cliff-Aware模型文件未找到"
        cfg = config["models"]["cliff_aware"]
        graph_data = smiles_to_graph_data(std_smi)
        if graph_data is None:
            return None, "分子图构建失败"
        from torch_geometric.data import Batch
        graph_batch = Batch.from_data_list([graph_data]).to(device)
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
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        with torch.no_grad():
            ecfp_t = torch.tensor(ecfp, dtype=torch.float32).unsqueeze(0).to(device)
            pred = model(ecfp_t, graph_batch).cpu().item()
        return pred, None

    else:
        return None, f"未知模型: {model_name}"


def init_session_state():
    defaults = {
        "pipeline": None,
        "split_data": None,
        "cliff_labels": None,
        "cliff_pairs_df": None,
        "datasets": None,
        "raw_df": None,
        "data_source": None,
        "target_id": None,
        "training_results": {},
        "training_running": False,
        "ablation_results": None,
        "training_done": False,
        "ablation_done": False,
        "current_page": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def ensure_page_isolation(page_name):
    if st.session_state.current_page != page_name:
        st.session_state.current_page = page_name


def reset_results_on_data_change():
    st.session_state.training_results = {}
    st.session_state.training_done = False
    st.session_state.ablation_results = None
    st.session_state.ablation_done = False


def process_uploaded_csv(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file)
        col_map = {}
        for col in df.columns:
            cl = col.lower().strip()
            if cl in ["smiles", "canonical_smiles", "smile", "smi"]:
                col_map[col] = "smiles"
            elif cl in ["exp_mean [nm]", "activity", "pchembl_value", "ic50", "ki", "ec50", "pic50"]:
                col_map[col] = "exp_mean [nM]"
        df = df.rename(columns=col_map)
        if "smiles" not in df.columns or "exp_mean [nM]" not in df.columns:
            return None, "CSV必须包含SMILES列和活性值列（如activity/pchembl_value/IC50等）"
        df["smiles"] = df["smiles"].astype(str)
        df["exp_mean [nM]"] = pd.to_numeric(df["exp_mean [nM]"], errors="coerce")
        df = df.dropna(subset=["smiles", "exp_mean [nM]"])
        if len(df) < 10:
            return None, f"有效数据不足10条（当前{len(df)}条），请上传更多数据"
        return df, None
    except Exception as e:
        return None, f"CSV解析失败: {str(e)}"


def run_pipeline_from_df(df, target_id="uploaded"):
    with st.spinner("正在处理数据（标准化SMILES、计算指纹、检测断崖）..."):
        pipeline = DataPipeline(config)
        pipeline.loader = MoleculeACEDataLoader(data_dir=config["data"]["raw_dir"], target_id=target_id)
        pipeline.loader.data = df
        processed_df = pipeline.loader.preprocess(
            df,
            radius=config["data"]["ecfp"]["radius"],
            n_bits=config["data"]["ecfp"]["n_bits"],
        )
        if len(processed_df) < 10:
            st.error("标准化后有效分子不足10个，请检查数据质量")
            return False
        smiles_list = processed_df["smiles_std"].tolist()
        activities_nM = processed_df["exp_mean [nM]"].values
        activities = nM_to_pIC50(activities_nM)
        ecfp_list = processed_df["ecfp"].tolist()
        pipeline.cliff_detector = CliffDetector(
            similarity_threshold=config["data"]["cliff"]["similarity_threshold"],
            potency_diff_threshold=config["data"]["cliff"]["potency_diff_threshold"],
            method=config["data"]["cliff"]["method"],
        )
        if config["data"]["cliff"]["method"] == "mmp":
            pipeline.cliff_detector.detect_cliffs_mmp(smiles_list, activities)
        else:
            pipeline.cliff_detector.detect_cliffs_by_similarity(smiles_list, activities, ecfp_list)
        cliff_labels = pipeline.cliff_detector.get_cliff_labels(len(smiles_list))
        cliff_pairs_df = pipeline.cliff_detector.get_cliff_pairs_df()
        pipeline.splitter = DataSplitter(
            method=config["data"]["split"]["method"],
            train_ratio=config["data"]["split"]["train_ratio"],
            val_ratio=config["data"]["split"]["val_ratio"],
            test_ratio=config["data"]["split"]["test_ratio"],
        )
        split_data = pipeline.splitter.split(smiles_list, activities, cliff_labels.tolist())
        pipeline.split_data = split_data
        pipeline.cliff_labels = cliff_labels
        pipeline.cliff_pairs_df = cliff_pairs_df
        datasets = pipeline.build_datasets(split_data, cliff_labels)
        st.session_state.pipeline = pipeline
        st.session_state.split_data = split_data
        st.session_state.cliff_labels = cliff_labels
        st.session_state.cliff_pairs_df = cliff_pairs_df
        st.session_state.datasets = datasets
        st.session_state.raw_df = processed_df
        st.session_state.target_id = target_id
        st.session_state.data_source = "uploaded"
        reset_results_on_data_change()
        return True


def run_pipeline_from_target(target_id):
    with st.spinner(f"正在加载靶点 {target_id} 数据..."):
        pipeline = DataPipeline(config)
        try:
            split_data, cliff_labels, cliff_pairs_df = pipeline.run(target_id, save_processed=False)
        except Exception as e:
            st.error(f"数据加载失败: {e}")
            return False
        datasets = pipeline.build_datasets(split_data, cliff_labels)
        st.session_state.pipeline = pipeline
        st.session_state.split_data = split_data
        st.session_state.cliff_labels = cliff_labels
        st.session_state.cliff_pairs_df = cliff_pairs_df
        st.session_state.datasets = datasets
        st.session_state.raw_df = pipeline.loader.data
        st.session_state.target_id = target_id
        st.session_state.data_source = "moleculeace"
        reset_results_on_data_change()
        return True


def train_single_model(model_name, datasets, train_loader, val_loader, test_loader,
                        device, target_id, epochs, patience, batch_size):
    if model_name == "mlp":
        cfg = config["models"]["mlp"]
        model = ECFPMLP(
            input_dim=config["data"]["ecfp"]["n_bits"],
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)
        loss_fn = RegressionLoss("huber")
        trainer = Trainer(model, optimizer, loss_fn, device, config["training"]["save_dir"], f"{target_id}_mlp")
        history = trainer.fit(train_loader, val_loader, epochs=epochs, patience=patience, scheduler=scheduler)
        pred_result = trainer.predict(test_loader)
        metrics = compute_all_metrics(pred_result["targets"], pred_result["predictions"],
                                       pred_result.get("cliff_labels"))
        return {"metrics": metrics, "predictions": pred_result, "history": history, "model_name": "mlp"}

    elif model_name == "rf":
        cfg = config["models"]["rf"]
        model = RandomForestModel(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_split=cfg["min_samples_split"],
            min_samples_leaf=cfg["min_samples_leaf"],
        )
        train_ecfp = np.stack([datasets["train"][i]["ecfp"].numpy() for i in range(len(datasets["train"]))])
        train_y = np.array([datasets["train"][i]["activity"].item() for i in range(len(datasets["train"]))])
        model.fit(train_ecfp, train_y)
        test_ecfp = np.stack([datasets["test"][i]["ecfp"].numpy() for i in range(len(datasets["test"]))])
        test_y = np.array([datasets["test"][i]["activity"].item() for i in range(len(datasets["test"]))])
        test_cliff = None
        try:
            test_cliff = np.array([datasets["test"][i]["is_cliff"].item() for i in range(len(datasets["test"]))])
        except (KeyError, AttributeError):
            pass
        predictions = model.predict(test_ecfp)
        metrics = compute_all_metrics(test_y, predictions, test_cliff)
        rf_path = os.path.join(config["training"]["save_dir"], f"{target_id}_rf_model.pkl")
        ensure_dir(config["training"]["save_dir"])
        with open(rf_path, "wb") as f:
            pickle.dump(model, f)
        return {
            "metrics": metrics,
            "predictions": {"predictions": predictions, "targets": test_y, "cliff_labels": test_cliff},
            "model_name": "rf",
        }

    elif model_name in ["gcn", "gin"]:
        cfg = config["models"].get(model_name, config["models"]["gcn"])
        if model_name == "gcn":
            model = GCNModel(node_dim=8, hidden_dim=cfg["hidden_dim"],
                             num_layers=cfg["num_layers"], dropout=cfg["dropout"]).to(device)
        else:
            model = GINModel(node_dim=8, hidden_dim=cfg["hidden_dim"],
                             num_layers=cfg["num_layers"], dropout=cfg["dropout"]).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)
        loss_fn = RegressionLoss("huber")
        trainer = Trainer(model, optimizer, loss_fn, device, config["training"]["save_dir"], f"{target_id}_{model_name}")
        history = trainer.fit(train_loader, val_loader, epochs=epochs, patience=patience, scheduler=scheduler)
        pred_result = trainer.predict(test_loader)
        metrics = compute_all_metrics(pred_result["targets"], pred_result["predictions"],
                                       pred_result.get("cliff_labels"))
        return {"metrics": metrics, "predictions": pred_result, "history": history, "model_name": model_name}

    elif model_name == "cliff_aware":
        cfg = config["models"]["cliff_aware"]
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
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)
        loss_fn = CliffAwareLoss(
            regression_weight=1.0,
            triplet_weight=cfg["triplet_weight"],
            triplet_margin=cfg["triplet_margin"],
        )
        pipeline = st.session_state.pipeline
        triplet_dataset = pipeline.build_triplet_dataset(datasets["train"], st.session_state.split_data)
        triplet_loader = DataLoader(
            triplet_dataset, batch_size=batch_size,
            shuffle=True, collate_fn=collate_triplets, num_workers=0,
        ) if len(triplet_dataset) > 0 else None
        trainer = CliffAwareTrainer(
            model, optimizer, loss_fn, device,
            config["training"]["save_dir"], f"{target_id}_cliff_aware",
            triplet_loader=triplet_loader, triplet_weight=cfg["triplet_weight"],
        )
        history = trainer.fit(train_loader, val_loader, epochs=epochs, patience=patience, scheduler=scheduler)
        pred_result = trainer.predict(test_loader)
        metrics = compute_all_metrics(pred_result["targets"], pred_result["predictions"],
                                       pred_result.get("cliff_labels"))
        return {"metrics": metrics, "predictions": pred_result, "history": history, "model_name": "cliff_aware"}

    else:
        raise ValueError(f"未知模型: {model_name}")
