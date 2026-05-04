import os
import torch
import numpy as np
import pandas as pd
import pickle
from tqdm import tqdm
from .dataset_loader import MoleculeACEDataLoader
from .cliff_detector import CliffDetector
from .dataset import MoleculeDataset, CliffTripletDataset, DataSplitter, collate_mol_graphs, collate_triplets
from .featurizer import compute_ecfp
from ..utils.helpers import load_config, ensure_dir


def nM_to_pIC50(nM_values):
    return 9.0 - np.log10(np.maximum(np.array(nM_values, dtype=np.float64), 1e-10))


def pIC50_to_nM(pIC50_values):
    return 10.0 ** (9.0 - np.array(pIC50_values, dtype=np.float64))


class DataPipeline:
    def __init__(self, config=None):
        if config is None:
            config = load_config()
        self.config = config
        self.data_config = config["data"]
        self.loader = None
        self.cliff_detector = None
        self.splitter = None
        self.split_data = None
        self.cliff_labels = None
        self.cliff_pairs_df = None

    def run(self, target_id=None, save_processed=True):
        target = target_id or self.data_config["targets"][0]
        print(f"[DataPipeline] Processing target: {target}")
        self.loader = MoleculeACEDataLoader(
            data_dir=self.data_config["raw_dir"],
            target_id=target,
        )
        csv_path = os.path.join(self.data_config["raw_dir"], f"{target}.csv")
        if os.path.exists(csv_path):
            df = self.loader.load_from_csv(csv_path)
        else:
            df = self.loader.load_from_moleculeace(target)
        df = self.loader.preprocess(
            df,
            radius=self.data_config["ecfp"]["radius"],
            n_bits=self.data_config["ecfp"]["n_bits"],
        )
        print(f"[DataPipeline] After preprocessing: {len(df)} molecules")
        smiles_list = df["smiles_std"].tolist()
        activities_nM = df["exp_mean [nM]"].values
        activities_pIC50 = nM_to_pIC50(activities_nM)
        ecfp_list = df["ecfp"].tolist()
        self.cliff_detector = CliffDetector(
            similarity_threshold=self.data_config["cliff"]["similarity_threshold"],
            potency_diff_threshold=self.data_config["cliff"]["potency_diff_threshold"],
            method=self.data_config["cliff"]["method"],
        )
        print("[DataPipeline] Detecting activity cliffs...")
        if self.data_config["cliff"]["method"] == "mmp":
            self.cliff_detector.detect_cliffs_mmp(smiles_list, activities_pIC50)
        else:
            self.cliff_detector.detect_cliffs_by_similarity(smiles_list, activities_pIC50, ecfp_list)
        self.cliff_labels = self.cliff_detector.get_cliff_labels(len(smiles_list))
        self.cliff_pairs_df = self.cliff_detector.get_cliff_pairs_df()
        n_cliff = np.sum(self.cliff_labels)
        print(f"[DataPipeline] Detected {n_cliff} cliff molecules, {len(self.cliff_detector.cliff_pairs)} cliff pairs")
        self.splitter = DataSplitter(
            method=self.data_config["split"]["method"],
            train_ratio=self.data_config["split"]["train_ratio"],
            val_ratio=self.data_config["split"]["val_ratio"],
            test_ratio=self.data_config["split"]["test_ratio"],
        )
        self.split_data = self.splitter.split(smiles_list, activities_pIC50, self.cliff_labels.tolist())
        print(f"[DataPipeline] Split: train={len(self.split_data['train']['smiles'])}, "
              f"val={len(self.split_data['val']['smiles'])}, test={len(self.split_data['test']['smiles'])}")
        if save_processed:
            self._save_processed(target)
        return self.split_data, self.cliff_labels, self.cliff_pairs_df

    def build_datasets(self, split_data=None, cliff_labels=None):
        if split_data is None:
            split_data = self.split_data
        if cliff_labels is None:
            cliff_labels = self.cliff_labels
        datasets = {}
        for split_name in ["train", "val", "test"]:
            sd = split_data[split_name]
            split_cliff = sd["cliff_labels"] if sd["cliff_labels"] is not None else None
            ecfp_fps = [compute_ecfp(s, self.data_config["ecfp"]["radius"], self.data_config["ecfp"]["n_bits"]) for s in sd["smiles"]]
            dataset = MoleculeDataset(
                smiles_list=sd["smiles"],
                activities=sd["activities"],
                ecfp_fps=ecfp_fps,
                cliff_labels=split_cliff,
                radius=self.data_config["ecfp"]["radius"],
                n_bits=self.data_config["ecfp"]["n_bits"],
            )
            datasets[split_name] = dataset
        return datasets

    def build_triplet_dataset(self, molecule_dataset, split_data=None):
        if split_data is None:
            split_data = self.split_data
        if self.cliff_detector is None:
            raise ValueError("Cliff detector not initialized. Run the pipeline first.")
        ecfp_list = [compute_ecfp(s, self.data_config["ecfp"]["radius"], self.data_config["ecfp"]["n_bits"]) for s in split_data["train"]["smiles"]]
        triplets = self.cliff_detector.get_triplet_data(
            split_data["train"]["smiles"],
            split_data["train"]["activities"],
            ecfp_list,
        )
        print(f"[DataPipeline] Generated {len(triplets)} triplets for training")
        return CliffTripletDataset(triplets, molecule_dataset)

    def _save_processed(self, target_id):
        save_dir = self.data_config["processed_dir"]
        ensure_dir(save_dir)
        if self.split_data is not None:
            for split_name in ["train", "val", "test"]:
                df = pd.DataFrame({
                    "smiles": self.split_data[split_name]["smiles"],
                    "activity_pIC50": self.split_data[split_name]["activities"],
                    "cliff_label": self.split_data[split_name]["cliff_labels"] if self.split_data[split_name]["cliff_labels"] is not None else 0,
                })
                df.to_csv(os.path.join(save_dir, f"{target_id}_{split_name}.csv"), index=False)
        if self.cliff_pairs_df is not None and len(self.cliff_pairs_df) > 0:
            self.cliff_pairs_df.to_csv(os.path.join(save_dir, f"{target_id}_cliff_pairs.csv"), index=False)
        meta = {
            "target_id": target_id,
            "n_molecules": len(self.split_data["train"]["smiles"]) + len(self.split_data["val"]["smiles"]) + len(self.split_data["test"]["smiles"]),
            "n_cliff": int(np.sum(self.cliff_labels)),
            "n_cliff_pairs": len(self.cliff_detector.cliff_pairs),
            "split_method": self.data_config["split"]["method"],
        }
        with open(os.path.join(save_dir, f"{target_id}_meta.pkl"), "wb") as f:
            pickle.dump(meta, f)
        print(f"[DataPipeline] Processed data saved to {save_dir}")
