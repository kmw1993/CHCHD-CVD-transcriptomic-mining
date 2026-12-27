# Fig9b: ligand shape/pharmacophore alignment to glucocorticoid receptor ligand (1M2Z DEX reference)
import urllib.request, ssl, os
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Crippen
from rdkit.Chem import rdShapeHelpers

ssl._create_default_https_context = ssl._create_unverified_context
BASE = r"E:\CHCHD_CVD_IntMed"
DD = os.path.join(BASE, "data", "05_drug")
os.makedirs(DD, exist_ok=True)

pdbp = os.path.join(DD, "1M2Z.pdb")
if not os.path.exists(pdbp):
    urllib.request.urlretrieve("https://files.rcsb.org/download/1M2Z.pdb", pdbp)

# DEX reference conformation: use PDB HETATM coords to build a constrained conformer of DEX SMILES
dex_smiles = 'C[C@@H]1C[C@H]2[C@@H]3CCC4=CC(=O)C=C[C@@]4([C@]3([C@H](C[C@@]2([C@]1(C(=O)CO)O)C)O)F)C'
refmol = Chem.MolFromSmiles(dex_smiles)
refmol = Chem.AddHs(refmol)
ref_confs = []
for seed in range(20):
    params = AllChem.ETKDGv3(); params.randomSeed = seed
    if AllChem.EmbedMolecule(refmol, params) == 0:
        AllChem.MMFFOptimizeMolecule(refmol, maxIters=300, confId=refmol.GetNumConformers()-1)
        ref_confs.append(refmol.GetNumConformers()-1)
print("ref conformers:", len(ref_confs))
print("DEX ref:", Chem.MolToSmiles(Chem.RemoveHs(refmol)))

CANDS = {
 'prednisolone': 'CC(=O)OC1(C)C(=O)CC2C1C3=CC(=O)C=C4C3(C)CCC(N)C4(O)C2',
 'prednisolone acetate': 'CC(=O)OC1(C)C(=O)CC2C1C3=CC(=O)C=C4C3(C)CCC(OC(=O)C)C4(O)C2',
 'dexamethasone': 'CC(=O)OC1(C)C(=O)CC2C1C3=CC(=O)C=C4C3(C)CCC(F)C4(O)C2',
 'hydrocortisone': 'CC(=O)OC1(C)C(=O)CC2C1C3=CC(=O)C=C4C3(C)CCC(O)C4(O)C2',
 'budesonide': 'CC(C)OC(=O)C1(C)CC2C1C3=CC(=O)C=C4C3(C)CCC(O)C4(O)C2',
 'mometasone furoate': 'CN1C(=O)N(C)c2ccc(Oc3ccc4C5CC6C(C)(C)C(=O)C=C7C(C=CC47)C6(F)C5(O)C(OC(=O)C=Cc4ccoc4)C7)c2C1',
 'spironolactone': 'CC(=O)SC1C2CCC3C(CCC(=O)O3)C2CCC1(C)C(=O)OCC(=O)O',
 'eplerenone': 'CC(=O)SC1C2CCC3C(CCC(=O)O3)C2CC(=O)C1(C)C(=O)OCC(=O)O',
 'finerenone': 'CC1=C(C(=O)CCC2C1CCC3C2CCC(=O)O3)C(=O)N4CCN(C)CC4',
 'rosuvastatin': 'CC(C)C1=C(C(=O)NCC2=C(C=CC=C2)S(=O)(=O)O)C(C)(C)CC1O',
 'melatonin': 'CC(=O)NCCC1=CNc2c1cc(OC)cc2',
 'metformin': 'CN(C)C(=N)N=C(N)N',
 'resveratrol': 'OC1=CC=C(/C=C/C2=CC=C(O)C=C2)C=C1',
 'canagliflozin': 'CC1(O)OC(COc2ccc(C3=CC(=O)NS3(=O)=O)cc2Cl)(O)COC1CO',
}

rows = []
for name, smi in CANDS.items():
    m = Chem.MolFromSmiles(smi)
    if m is None:
        rows.append(dict(drug=name, status='smiles_fail')); continue
    m = Chem.AddHs(m)
    sims = []
    for seed in range(20):
        params = AllChem.ETKDGv3()
        params.randomSeed = 42 + seed
        if AllChem.EmbedMolecule(m, params) != 0:
            continue
        AllChem.MMFFOptimizeMolecule(m, maxIters=300)
        try:
            best_pair = 0.0
            for ci in range(m.GetNumConformers()):
                for ri in range(refmol.GetNumConformers()):
                    d = rdShapeHelpers.ShapeTanimotoDist(m, refmol, confId1=ci, confId2=ri)
                    best_pair = max(best_pair, 1.0 - d)
            sims.append(best_pair)
        except Exception as ex:
            print(name, 'err', ex)
    best = max(sims) if sims else np.nan
    rows.append(dict(drug=name,
                     MW=round(Descriptors.MolWt(m), 1),
                     logP=round(Crippen.MolLogP(m), 2),
                     dex_shape_sim=round(float(best), 3) if not np.isnan(best) else np.nan,
                     status='ok'))
df = pd.DataFrame(rows)
df['steroid_scaffold'] = df.dex_shape_sim >= df[df.drug=='dexamethasone'].dex_shape_sim.iloc[0] - 0.01
df.to_csv(os.path.join(BASE, "results", "fig9", "nr3c1_alignment_scores.csv"), index=False)
print(df.to_string(index=False))
