import os
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem import MolStandardize
from rdkit import DataStructs
from tqdm import tqdm


def standardize_smiles(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        cleaner = MolStandardize.rdMolStandardize.Cleanup(mol)
        try:
            mol_charged = MolStandardize.rdMolStandardize.ChargeParent(cleaner)
            if mol_charged is not None:
                cleaner = mol_charged
        except Exception:
            pass
        try:
            mol_isomer = MolStandardize.rdMolStandardize.IsotopeParent(cleaner)
            if mol_isomer is not None:
                cleaner = mol_isomer
        except Exception:
            pass
        canon = Chem.MolToSmiles(cleaner, isomericSmiles=True)
        return canon
    except Exception:
        return None


def compute_ecfp(smiles, radius=2, n_bits=2048):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        arr = np.zeros(n_bits, dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr
    except Exception:
        return None


def compute_molecular_features(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        features = {}
        features["mw"] = Descriptors.MolWt(mol)
        features["logp"] = Descriptors.MolLogP(mol)
        features["tpsa"] = Descriptors.TPSA(mol)
        features["hba"] = Descriptors.NumHAcceptors(mol)
        features["hbd"] = Descriptors.NumHDonors(mol)
        features["rotatable_bonds"] = Descriptors.NumRotatableBonds(mol)
        features["aromatic_rings"] = Descriptors.NumAromaticRings(mol)
        features["heavy_atoms"] = mol.GetNumHeavyAtoms()
        features["num_atoms"] = mol.GetNumAtoms()
        features["num_bonds"] = mol.GetNumBonds()
        features["num_rings"] = Descriptors.RingCount(mol)
        features["fraction_csp3"] = Descriptors.FractionCSP3(mol)
        return features
    except Exception:
        return None


def tanimoto_similarity(fp1, fp2):
    intersection = np.sum(fp1 * fp2)
    union = np.sum((fp1 + fp2) > 0)
    if union == 0:
        return 0.0
    return intersection / union


def smiles_to_mol(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None
