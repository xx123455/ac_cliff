import os
import torch
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit import DataStructs
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from torch.utils.data import Dataset
from .featurizer import compute_ecfp, compute_molecular_features


class MoleculeDataset(Dataset):
    def __init__(self, smiles_list, activities, ecfp_fps=None, cliff_labels=None, radius=2, n_bits=2048):
        self.smiles_list = smiles_list
        self.activities = np.array(activities, dtype=np.float32)
        self.cliff_labels = cliff_labels
        if ecfp_fps is not None:
            self.ecfp_fps = np.array(ecfp_fps, dtype=np.float32)
        else:
            self.ecfp_fps = np.array(
                [compute_ecfp(s, radius, n_bits) for s in tqdm(smiles_list, desc="Computing ECFP")],
                dtype=np.float32,
            )
        self.mol_graphs = []
        for s in tqdm(smiles_list, desc="Building molecular graphs"):
            self.mol_graphs.append(self._smiles_to_graph(s))

    def _smiles_to_graph(self, smiles):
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
        return {
            "atom_features": np.array(atom_features, dtype=np.float32),
            "edge_index": np.array(edge_index, dtype=np.int64).T if edge_index else np.zeros((2, 0), dtype=np.int64),
            "edge_attr": np.array(edge_attr, dtype=np.float32) if edge_attr else np.zeros((0, 3), dtype=np.float32),
            "num_atoms": len(atom_features),
        }

    def __len__(self):
        return len(self.smiles_list)

    def __getitem__(self, idx):
        ecfp = torch.tensor(self.ecfp_fps[idx], dtype=torch.float32)
        activity = torch.tensor(self.activities[idx], dtype=torch.float32)
        graph = self.mol_graphs[idx]
        item = {
            "ecfp": ecfp,
            "activity": activity,
            "smiles": self.smiles_list[idx],
            "idx": idx,
        }
        if graph is not None:
            item["atom_features"] = torch.tensor(graph["atom_features"], dtype=torch.float32)
            item["edge_index"] = torch.tensor(graph["edge_index"], dtype=torch.long)
            item["edge_attr"] = torch.tensor(graph["edge_attr"], dtype=torch.float32)
            item["num_atoms"] = graph["num_atoms"]
        if self.cliff_labels is not None:
            item["is_cliff"] = torch.tensor(self.cliff_labels[idx], dtype=torch.float32)
        return item


class CliffTripletDataset(Dataset):
    def __init__(self, triplets, molecule_dataset):
        self.triplets = triplets
        self.molecule_dataset = molecule_dataset

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        anchor_idx, positive_idx, negative_idx = self.triplets[idx]
        anchor = self.molecule_dataset[anchor_idx]
        positive = self.molecule_dataset[positive_idx]
        negative = self.molecule_dataset[negative_idx]
        return {
            "anchor": anchor,
            "positive": positive,
            "negative": negative,
        }


def collate_mol_graphs(batch):
    from torch_geometric.data import Data, Batch
    ecfp_list = []
    activity_list = []
    smiles_list = []
    idx_list = []
    cliff_label_list = []
    graph_list = []
    has_cliff = False
    for item in batch:
        ecfp_list.append(item["ecfp"])
        activity_list.append(item["activity"])
        smiles_list.append(item["smiles"])
        idx_list.append(item["idx"])
        if "is_cliff" in item:
            cliff_label_list.append(item["is_cliff"])
            has_cliff = True
        if "atom_features" in item and item["atom_features"] is not None:
            g = Data(
                x=item["atom_features"],
                edge_index=item["edge_index"],
                edge_attr=item["edge_attr"],
            )
            graph_list.append(g)
        else:
            g = Data(x=torch.zeros(1, 8), edge_index=torch.zeros(2, 0, dtype=torch.long))
            graph_list.append(g)
    result = {
        "ecfp": torch.stack(ecfp_list),
        "activity": torch.stack(activity_list),
        "smiles": smiles_list,
        "idx": idx_list,
        "graph": Batch.from_data_list(graph_list),
    }
    if has_cliff:
        result["is_cliff"] = torch.stack(cliff_label_list)
    return result


def collate_triplets(batch):
    anchors = collate_mol_graphs([item["anchor"] for item in batch])
    positives = collate_mol_graphs([item["positive"] for item in batch])
    negatives = collate_mol_graphs([item["negative"] for item in batch])
    return {
        "anchor": anchors,
        "positive": positives,
        "negative": negatives,
    }


class DataSplitter:
    def __init__(self, method="scaffold", train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
        self.method = method
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

    def split(self, smiles_list, activities, cliff_labels=None):
        if self.method == "scaffold":
            return self._scaffold_split(smiles_list, activities, cliff_labels)
        elif self.method == "random":
            return self._random_split(smiles_list, activities, cliff_labels)
        elif self.method == "stratified":
            return self._stratified_split(smiles_list, activities, cliff_labels)
        else:
            raise ValueError(f"Unknown split method: {self.method}")

    def _random_split(self, smiles_list, activities, cliff_labels):
        n = len(smiles_list)
        indices = np.arange(n)
        np.random.seed(self.seed)
        np.random.shuffle(indices)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)
        train_idx = indices[:n_train]
        val_idx = indices[n_train : n_train + n_val]
        test_idx = indices[n_train + n_val :]
        return self._build_split_data(smiles_list, activities, cliff_labels, train_idx, val_idx, test_idx)

    def _scaffold_split(self, smiles_list, activities, cliff_labels):
        from rdkit.Chem.Scaffolds import MurckoScaffold
        scaffolds = {}
        for idx, smiles in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            try:
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            except Exception:
                scaffold = "unknown"
            if scaffold not in scaffolds:
                scaffolds[scaffold] = []
            scaffolds[scaffold].append(idx)
        scaffold_sets = sorted(scaffolds.values(), key=lambda x: len(x), reverse=True)
        train_idx, val_idx, test_idx = [], [], []
        n = len(smiles_list)
        n_train = int(n * self.train_ratio)
        n_val = int(n * self.val_ratio)
        for scaffold_set in scaffold_sets:
            if len(train_idx) + len(scaffold_set) <= n_train:
                train_idx.extend(scaffold_set)
            elif len(val_idx) + len(scaffold_set) <= n_val:
                val_idx.extend(scaffold_set)
            else:
                test_idx.extend(scaffold_set)
        return self._build_split_data(smiles_list, activities, cliff_labels, train_idx, val_idx, test_idx)

    def _stratified_split(self, smiles_list, activities, cliff_labels):
        n = len(smiles_list)
        if cliff_labels is None:
            return self._random_split(smiles_list, activities, cliff_labels)
        cliff_indices = np.where(np.array(cliff_labels) == 1)[0]
        non_cliff_indices = np.where(np.array(cliff_labels) == 0)[0]
        np.random.seed(self.seed)
        np.random.shuffle(cliff_indices)
        np.random.shuffle(non_cliff_indices)
        n_cliff_train = int(len(cliff_indices) * self.train_ratio)
        n_cliff_val = int(len(cliff_indices) * self.val_ratio)
        n_non_cliff_train = int(len(non_cliff_indices) * self.train_ratio)
        n_non_cliff_val = int(len(non_cliff_indices) * self.val_ratio)
        train_idx = np.concatenate([cliff_indices[:n_cliff_train], non_cliff_indices[:n_non_cliff_train]])
        val_idx = np.concatenate([
            cliff_indices[n_cliff_train : n_cliff_train + n_cliff_val],
            non_cliff_indices[n_non_cliff_train : n_non_cliff_train + n_non_cliff_val],
        ])
        test_idx = np.concatenate([
            cliff_indices[n_cliff_train + n_cliff_val :],
            non_cliff_indices[n_non_cliff_train + n_non_cliff_val :],
        ])
        return self._build_split_data(smiles_list, activities, cliff_labels, train_idx, val_idx, test_idx)

    def _build_split_data(self, smiles_list, activities, cliff_labels, train_idx, val_idx, test_idx):
        def _subset(indices):
            s = [smiles_list[i] for i in indices]
            a = [activities[i] for i in indices]
            c = [cliff_labels[i] for i in indices] if cliff_labels is not None else None
            return s, a, c, list(indices)

        train_data = _subset(train_idx)
        val_data = _subset(val_idx)
        test_data = _subset(test_idx)
        return {
            "train": {"smiles": train_data[0], "activities": train_data[1], "cliff_labels": train_data[2], "indices": train_data[3]},
            "val": {"smiles": val_data[0], "activities": val_data[1], "cliff_labels": val_data[2], "indices": val_data[3]},
            "test": {"smiles": test_data[0], "activities": test_data[1], "cliff_labels": test_data[2], "indices": test_data[3]},
        }
