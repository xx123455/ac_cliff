import os
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import DataStructs
from tqdm import tqdm
from .featurizer import standardize_smiles, compute_ecfp, tanimoto_similarity


class MoleculeACEDataLoader:
    def __init__(self, data_dir, target_id=None):
        self.data_dir = data_dir
        self.target_id = target_id
        self.data = None

    def load_from_csv(self, filepath=None):
        if filepath is None:
            filepath = os.path.join(self.data_dir, f"{self.target_id}.csv")
        df = pd.read_csv(filepath)
        required_cols = ["smiles", "exp_mean [nM]"]
        for col in required_cols:
            if col not in df.columns:
                if col == "exp_mean [nM]" and "pchembl_value" in df.columns:
                    df = df.rename(columns={"pchembl_value": "exp_mean [nM]"})
                elif col == "exp_mean [nM]" and "activity" in df.columns:
                    df = df.rename(columns={"activity": "exp_mean [nM]"})
                else:
                    raise ValueError(f"Missing required column: {col}")
        if "smiles" not in df.columns and "canonical_smiles" in df.columns:
            df = df.rename(columns={"canonical_smiles": "smiles"})
        df = df.dropna(subset=["smiles", "exp_mean [nM]"])
        df["smiles"] = df["smiles"].astype(str)
        df["exp_mean [nM]"] = pd.to_numeric(df["exp_mean [nM]"], errors="coerce")
        df = df.dropna(subset=["exp_mean [nM]"])
        self.data = df
        return df

    def load_from_moleculeace(self, target_id=None):
        try:
            from MoleculeACE.benchmark import Data
            target = target_id or self.target_id
            data = Data(target)
            df = pd.DataFrame({
                "smiles": data.smiles,
                "exp_mean [nM]": data.y,
            })
            if hasattr(data, "cliff_mols") and data.cliff_mols is not None:
                df["is_cliff"] = data.cliff_mols
            self.data = df
            return df
        except ImportError:
            raise ImportError(
                "MoleculeACE package not found. Install with: pip install MoleculeACE"
            )

    def preprocess(self, df=None, radius=2, n_bits=2048):
        if df is None:
            df = self.data
        if df is None:
            raise ValueError("No data loaded. Call load_from_csv or load_from_moleculeace first.")
        df = df.copy()
        tqdm.pandas(desc="Standardizing SMILES")
        df["smiles_std"] = df["smiles"].progress_apply(standardize_smiles)
        df = df.dropna(subset=["smiles_std"])
        df = df.drop_duplicates(subset=["smiles_std"], keep="first")
        tqdm.pandas(desc="Computing ECFP fingerprints")
        df["ecfp"] = df["smiles_std"].progress_apply(
            lambda s: compute_ecfp(s, radius=radius, n_bits=n_bits)
        )
        df = df.dropna(subset=["ecfp"])
        df = df.reset_index(drop=True)
        self.data = df
        return df

    def get_data(self):
        return self.data

    def get_smiles_list(self):
        if self.data is None:
            return []
        return self.data["smiles_std"].tolist()

    def get_activities(self):
        if self.data is None:
            return np.array([])
        return self.data["exp_mean [nM]"].values

    def get_ecfp_matrix(self):
        if self.data is None:
            return np.array([])
        return np.stack(self.data["ecfp"].values)
