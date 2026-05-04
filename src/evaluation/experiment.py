import os
import torch
import numpy as np
import pandas as pd
from itertools import product
from tqdm import tqdm
from ..models.baseline import ECFPMLP, RandomForestModel
from ..models.gcn import GCNModel
from ..models.gin import GINModel
from ..models.cliff_aware import CliffAwareModel, CliffAwareModelAblation
from ..training.losses import CliffAwareLoss, RegressionLoss
from ..training.trainer import Trainer, CliffAwareTrainer
from ..data.dataset import MoleculeDataset, CliffTripletDataset, collate_mol_graphs, collate_triplets, DataSplitter
from ..data.pipeline import DataPipeline
from .metrics import compute_all_metrics, bootstrap_confidence_interval, paired_t_test, wilcoxon_test
from ..utils.helpers import load_config, set_seed, get_device, ensure_dir
from torch.utils.data import DataLoader
import torch
import torch.nn as nn


class ExperimentRunner:
    def __init__(self, config=None):
        if config is None:
            config = load_config()
        self.config = config
        self.results = {}
        self.all_predictions = {}

    def run_single_target(self, target_id, model_names=None):
        set_seed(self.config["project"]["seed"])
        device = get_device(self.config["training"]["device"])
        pipeline = DataPipeline(self.config)
        split_data, cliff_labels, cliff_pairs_df = pipeline.run(target_id)
        datasets = pipeline.build_datasets(split_data, cliff_labels)
        train_loader = DataLoader(
            datasets["train"], batch_size=self.config["models"]["mlp"]["batch_size"],
            shuffle=True, collate_fn=collate_mol_graphs, num_workers=0,
        )
        val_loader = DataLoader(
            datasets["val"], batch_size=self.config["models"]["mlp"]["batch_size"],
            shuffle=False, collate_fn=collate_mol_graphs, num_workers=0,
        )
        test_loader = DataLoader(
            datasets["test"], batch_size=self.config["models"]["mlp"]["batch_size"],
            shuffle=False, collate_fn=collate_mol_graphs, num_workers=0,
        )
        if model_names is None:
            model_names = ["mlp", "rf", "gcn", "gin", "cliff_aware"]
        target_results = {}
        for model_name in model_names:
            print(f"\n{'='*50}")
            print(f"Training {model_name} on {target_id}")
            print(f"{'='*50}")
            result = self._train_and_evaluate(
                model_name, datasets, train_loader, val_loader, test_loader,
                device, target_id, pipeline, split_data,
            )
            target_results[model_name] = result
        self.results[target_id] = target_results
        return target_results

    def _train_and_evaluate(self, model_name, datasets, train_loader, val_loader, test_loader,
                            device, target_id, pipeline, split_data):
        if model_name == "mlp":
            return self._train_mlp(datasets, train_loader, val_loader, test_loader, device, target_id)
        elif model_name == "rf":
            return self._train_rf(datasets, test_loader, target_id)
        elif model_name == "gcn":
            return self._train_gnn("gcn", datasets, train_loader, val_loader, test_loader, device, target_id)
        elif model_name == "gin":
            return self._train_gnn("gin", datasets, train_loader, val_loader, test_loader, device, target_id)
        elif model_name == "cliff_aware":
            return self._train_cliff_aware(datasets, train_loader, val_loader, test_loader,
                                           device, target_id, pipeline, split_data)
        else:
            raise ValueError(f"Unknown model: {model_name}")

    def _train_mlp(self, datasets, train_loader, val_loader, test_loader, device, target_id):
        cfg = self.config["models"]["mlp"]
        model = ECFPMLP(
            input_dim=self.config["data"]["ecfp"]["n_bits"],
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        loss_fn = RegressionLoss("huber")
        trainer = Trainer(model, optimizer, loss_fn, device, self.config["training"]["save_dir"], f"{target_id}_mlp")
        history = trainer.fit(train_loader, val_loader, epochs=cfg["epochs"], patience=cfg["patience"])
        pred_result = trainer.predict(test_loader)
        metrics = compute_all_metrics(pred_result["targets"], pred_result["predictions"],
                                       pred_result.get("cliff_labels"))
        return {"metrics": metrics, "predictions": pred_result, "history": history, "model_name": "mlp"}

    def _train_rf(self, datasets, test_loader, target_id):
        cfg = self.config["models"]["rf"]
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
        return {
            "metrics": metrics,
            "predictions": {"predictions": predictions, "targets": test_y, "cliff_labels": test_cliff},
            "model_name": "rf",
        }

    def _train_gnn(self, gnn_type, datasets, train_loader, val_loader, test_loader, device, target_id):
        cfg = self.config["models"].get(gnn_type, self.config["models"]["gcn"])
        if gnn_type == "gcn":
            model = GCNModel(
                node_dim=8, hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"], dropout=cfg["dropout"],
            ).to(device)
        else:
            model = GINModel(
                node_dim=8, hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"], dropout=cfg["dropout"],
            ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        loss_fn = RegressionLoss("huber")
        trainer = Trainer(model, optimizer, loss_fn, device, self.config["training"]["save_dir"], f"{target_id}_{gnn_type}")
        history = trainer.fit(train_loader, val_loader, epochs=cfg["epochs"], patience=cfg["patience"])
        pred_result = trainer.predict(test_loader)
        metrics = compute_all_metrics(pred_result["targets"], pred_result["predictions"],
                                       pred_result.get("cliff_labels"))
        return {"metrics": metrics, "predictions": pred_result, "history": history, "model_name": gnn_type}

    def _train_cliff_aware(self, datasets, train_loader, val_loader, test_loader,
                           device, target_id, pipeline, split_data):
        cfg = self.config["models"]["cliff_aware"]
        model = CliffAwareModel(
            ecfp_input_dim=self.config["data"]["ecfp"]["n_bits"],
            ecfp_hidden_dims=cfg["ecfp_hidden_dims"],
            gnn_hidden_dim=cfg["gnn_hidden_dim"],
            gnn_num_layers=cfg["gnn_num_layers"],
            gnn_type=cfg["gnn_type"],
            fusion_hidden_dim=cfg["fusion_hidden_dim"],
            fusion_output_dim=cfg["fusion_output_dim"],
            dropout=cfg["dropout"],
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
        loss_fn = CliffAwareLoss(
            regression_weight=1.0,
            triplet_weight=cfg["triplet_weight"],
            triplet_margin=cfg["triplet_margin"],
        )
        triplet_dataset = pipeline.build_triplet_dataset(datasets["train"], split_data)
        triplet_loader = DataLoader(
            triplet_dataset, batch_size=cfg["batch_size"],
            shuffle=True, collate_fn=collate_triplets, num_workers=0,
        ) if len(triplet_dataset) > 0 else None
        trainer = CliffAwareTrainer(
            model, optimizer, loss_fn, device,
            self.config["training"]["save_dir"], f"{target_id}_cliff_aware",
            triplet_loader=triplet_loader, triplet_weight=cfg["triplet_weight"],
        )
        history = trainer.fit(train_loader, val_loader, epochs=cfg["epochs"], patience=cfg["patience"])
        pred_result = trainer.predict(test_loader)
        metrics = compute_all_metrics(pred_result["targets"], pred_result["predictions"],
                                       pred_result.get("cliff_labels"))
        return {"metrics": metrics, "predictions": pred_result, "history": history, "model_name": "cliff_aware"}

    def run_ablation(self, target_id):
        set_seed(self.config["project"]["seed"])
        device = get_device(self.config["training"]["device"])
        pipeline = DataPipeline(self.config)
        split_data, cliff_labels, cliff_pairs_df = pipeline.run(target_id)
        datasets = pipeline.build_datasets(split_data, cliff_labels)
        train_loader = DataLoader(
            datasets["train"], batch_size=self.config["models"]["mlp"]["batch_size"],
            shuffle=True, collate_fn=collate_mol_graphs, num_workers=0,
        )
        val_loader = DataLoader(
            datasets["val"], batch_size=self.config["models"]["mlp"]["batch_size"],
            shuffle=False, collate_fn=collate_mol_graphs, num_workers=0,
        )
        test_loader = DataLoader(
            datasets["test"], batch_size=self.config["models"]["mlp"]["batch_size"],
            shuffle=False, collate_fn=collate_mol_graphs, num_workers=0,
        )
        ablation_configs = [
            {"name": "full_model", "use_ecfp": True, "use_gnn": True, "use_triplet": True},
            {"name": "no_triplet", "use_ecfp": True, "use_gnn": True, "use_triplet": False},
            {"name": "ecfp_only", "use_ecfp": True, "use_gnn": False, "use_triplet": False},
            {"name": "gnn_only", "use_ecfp": False, "use_gnn": True, "use_triplet": False},
            {"name": "no_ecfp", "use_ecfp": False, "use_gnn": True, "use_triplet": True},
            {"name": "no_gnn", "use_ecfp": True, "use_gnn": False, "use_triplet": True},
        ]
        ablation_results = {}
        for ablation_cfg in ablation_configs:
            print(f"\nAblation: {ablation_cfg['name']}")
            cfg = self.config["models"]["cliff_aware"]
            if ablation_cfg["use_ecfp"] and ablation_cfg["use_gnn"]:
                model = CliffAwareModel(
                    ecfp_input_dim=self.config["data"]["ecfp"]["n_bits"],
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
                    ecfp_input_dim=self.config["data"]["ecfp"]["n_bits"],
                    ecfp_hidden_dims=cfg["ecfp_hidden_dims"],
                    gnn_hidden_dim=cfg["gnn_hidden_dim"],
                    gnn_num_layers=cfg["gnn_num_layers"],
                    gnn_type=cfg["gnn_type"],
                    fusion_hidden_dim=cfg["fusion_hidden_dim"],
                    fusion_output_dim=cfg["fusion_output_dim"],
                    dropout=cfg["dropout"],
                    use_ecfp_branch=ablation_cfg["use_ecfp"],
                    use_gnn_branch=ablation_cfg["use_gnn"],
                ).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
            loss_fn = CliffAwareLoss(triplet_weight=cfg["triplet_weight"] if ablation_cfg["use_triplet"] else 0.0)
            triplet_loader = None
            if ablation_cfg["use_triplet"]:
                triplet_dataset = pipeline.build_triplet_dataset(datasets["train"], split_data)
                if len(triplet_dataset) > 0:
                    triplet_loader = DataLoader(
                        triplet_dataset, batch_size=cfg["batch_size"],
                        shuffle=True, collate_fn=collate_triplets, num_workers=0,
                    )
            trainer = CliffAwareTrainer(
                model, optimizer, loss_fn, device,
                self.config["training"]["save_dir"], f"{target_id}_ablation_{ablation_cfg['name']}",
                triplet_loader=triplet_loader,
            )
            history = trainer.fit(train_loader, val_loader, epochs=cfg["epochs"], patience=cfg["patience"])
            pred_result = trainer.predict(test_loader)
            metrics = compute_all_metrics(pred_result["targets"], pred_result["predictions"],
                                           pred_result.get("cliff_labels"))
            ablation_results[ablation_cfg["name"]] = {
                "metrics": metrics, "predictions": pred_result, "history": history,
            }
        return ablation_results

    def statistical_comparison(self, target_id, n_bootstrap=1000):
        if target_id not in self.results:
            raise ValueError(f"No results for {target_id}. Run experiments first.")
        target_results = self.results[target_id]
        model_names = list(target_results.keys())
        comparison = {}
        for i, j in product(range(len(model_names)), repeat=2):
            if i >= j:
                continue
            name_a = model_names[i]
            name_b = model_names[j]
            preds_a = target_results[name_a]["predictions"]["predictions"]
            preds_b = target_results[name_b]["predictions"]["predictions"]
            targets = target_results[name_a]["predictions"]["targets"]
            errors_a = (preds_a - targets) ** 2
            errors_b = (preds_b - targets) ** 2
            t_test = paired_t_test(errors_a, errors_b)
            w_test = wilcoxon_test(errors_a, errors_b)
            cliff_labels = target_results[name_a]["predictions"].get("cliff_labels")
            if cliff_labels is not None:
                cliff_mask = cliff_labels == 1
                if cliff_mask.sum() > 1:
                    cliff_errors_a = errors_a[cliff_mask]
                    cliff_errors_b = errors_b[cliff_mask]
                    cliff_t_test = paired_t_test(cliff_errors_a, cliff_errors_b)
                    cliff_w_test = wilcoxon_test(cliff_errors_a, cliff_errors_b)
                else:
                    cliff_t_test = None
                    cliff_w_test = None
            else:
                cliff_t_test = None
                cliff_w_test = None
            comparison[f"{name_a}_vs_{name_b}"] = {
                "t_test": t_test,
                "wilcoxon": w_test,
                "cliff_t_test": cliff_t_test,
                "cliff_wilcoxon": cliff_w_test,
            }
        return comparison

    def get_results_summary(self, target_id=None):
        if target_id:
            targets = {target_id: self.results[target_id]}
        else:
            targets = self.results
        rows = []
        for tid, target_results in targets.items():
            for model_name, result in target_results.items():
                row = {"target": tid, "model": model_name}
                row.update(result["metrics"])
                rows.append(row)
        return pd.DataFrame(rows)

    def save_results(self, save_dir="results"):
        ensure_dir(save_dir)
        summary = self.get_results_summary()
        summary.to_csv(os.path.join(save_dir, "results_summary.csv"), index=False)
        for target_id, target_results in self.results.items():
            for model_name, result in target_results.items():
                if "predictions" in result:
                    pred_df = pd.DataFrame({
                        "target": result["predictions"]["targets"],
                        "prediction": result["predictions"]["predictions"],
                    })
                    if "cliff_labels" in result["predictions"] and result["predictions"]["cliff_labels"] is not None:
                        pred_df["cliff_label"] = result["predictions"]["cliff_labels"]
                    pred_df.to_csv(os.path.join(save_dir, f"{target_id}_{model_name}_predictions.csv"), index=False)
        print(f"Results saved to {save_dir}")
