import os
import numpy as np
import pandas as pd
from itertools import combinations
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs
from tqdm import tqdm
from .featurizer import compute_ecfp, tanimoto_similarity


class CliffDetector:
    def __init__(self, similarity_threshold=0.9, potency_diff_threshold=100, method="mmp"):
        self.similarity_threshold = similarity_threshold
        self.potency_diff_threshold = potency_diff_threshold
        self.method = method
        self.cliff_pairs = []
        self.cliff_mol_indices = set()

    def detect_cliffs_by_similarity(self, smiles_list, activities, ecfp_list=None, radius=2, n_bits=2048):
        n = len(smiles_list)
        if ecfp_list is None:
            ecfp_list = [compute_ecfp(s, radius, n_bits) for s in tqdm(smiles_list, desc="Computing ECFP")]
        activities = np.array(activities)
        self.cliff_pairs = []
        self.cliff_mol_indices = set()
        for i, j in tqdm(combinations(range(n), 2), total=n * (n - 1) // 2, desc="Detecting cliffs"):
            if ecfp_list[i] is None or ecfp_list[j] is None:
                continue
            sim = tanimoto_similarity(ecfp_list[i], ecfp_list[j])
            if sim >= self.similarity_threshold:
                act_diff = abs(activities[i] - activities[j])
                if act_diff >= self.potency_diff_threshold:
                    self.cliff_pairs.append({
                        "idx_i": i,
                        "idx_j": j,
                        "smiles_i": smiles_list[i],
                        "smiles_j": smiles_list[j],
                        "activity_i": activities[i],
                        "activity_j": activities[j],
                        "activity_diff": act_diff,
                        "similarity": sim,
                    })
                    self.cliff_mol_indices.add(i)
                    self.cliff_mol_indices.add(j)
        return self.cliff_pairs

    def detect_cliffs_mmp(self, smiles_list, activities):
        activities = np.array(activities)
        self.cliff_pairs = []
        self.cliff_mol_indices = set()
        mmp_pairs = self._find_mmp_pairs(smiles_list)
        for i, j, sim in tqdm(mmp_pairs, desc="Processing MMP pairs"):
            act_diff = abs(activities[i] - activities[j])
            if act_diff >= self.potency_diff_threshold:
                self.cliff_pairs.append({
                    "idx_i": i,
                    "idx_j": j,
                    "smiles_i": smiles_list[i],
                    "smiles_j": smiles_list[j],
                    "activity_i": activities[i],
                    "activity_j": activities[j],
                    "activity_diff": act_diff,
                    "similarity": sim,
                })
                self.cliff_mol_indices.add(i)
                self.cliff_mol_indices.add(j)
        return self.cliff_pairs

    def _find_mmp_pairs(self, smiles_list, radius=2, n_bits=2048):
        mols = []
        valid_indices = []
        for idx, s in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                mols.append(mol)
                valid_indices.append(idx)
        core_smiles_to_indices = {}
        for mol_idx, mol in enumerate(tqdm(mols, desc="Finding MMP cores")):
            idx = valid_indices[mol_idx]
            cores = self._extract_cores(mol, radius)
            for core in cores:
                if core not in core_smiles_to_indices:
                    core_smiles_to_indices[core] = []
                core_smiles_to_indices[core].append(idx)
        pairs = []
        ecfp_cache = {}
        for core, indices in core_smiles_to_indices.items():
            if len(indices) < 2:
                continue
            for i, j in combinations(indices, 2):
                if i not in ecfp_cache:
                    ecfp_cache[i] = compute_ecfp(smiles_list[i], radius, n_bits)
                if j not in ecfp_cache:
                    ecfp_cache[j] = compute_ecfp(smiles_list[j], radius, n_bits)
                if ecfp_cache[i] is not None and ecfp_cache[j] is not None:
                    sim = tanimoto_similarity(ecfp_cache[i], ecfp_cache[j])
                    if sim >= self.similarity_threshold:
                        pairs.append((i, j, sim))
        return pairs

    def _extract_cores(self, mol, radius):
        cores = set()
        try:
            from rdkit.Chem import rdMMPA
            frags = rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False)
            for core_smiles, _ in frags:
                if core_smiles and core_smiles != "*":
                    cores.add(core_smiles)
        except (ImportError, Exception):
            pass
        return cores

    def get_cliff_labels(self, n_molecules):
        labels = np.zeros(n_molecules, dtype=np.int32)
        for idx in self.cliff_mol_indices:
            if idx < n_molecules:
                labels[idx] = 1
        return labels

    def get_cliff_pairs_df(self):
        if not self.cliff_pairs:
            return pd.DataFrame()
        return pd.DataFrame(self.cliff_pairs)

    def get_triplet_data(self, smiles_list, activities, ecfp_list=None):
        activities = np.array(activities, dtype=np.float32)
        smiles_to_idx = {s: i for i, s in enumerate(smiles_list)}
        triplets = []
        for pair in self.cliff_pairs:
            si, sj = pair["smiles_i"], pair["smiles_j"]
            if si not in smiles_to_idx or sj not in smiles_to_idx:
                continue
            i, j = smiles_to_idx[si], smiles_to_idx[sj]
            if activities[i] > activities[j]:
                anchor, positive = i, j
            else:
                anchor, positive = j, i
            neg_candidates = []
            for k in range(len(smiles_list)):
                if k == anchor or k == positive:
                    continue
                if ecfp_list is not None and ecfp_list[anchor] is not None and ecfp_list[k] is not None:
                    sim = tanimoto_similarity(ecfp_list[anchor], ecfp_list[k])
                    if sim < self.similarity_threshold:
                        neg_candidates.append(k)
            if neg_candidates:
                neg_idx = np.random.choice(neg_candidates)
                triplets.append((anchor, positive, int(neg_idx)))
        return triplets
