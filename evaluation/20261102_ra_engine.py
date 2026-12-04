"""Load the frozen official ChEMBL XGBoost RAscore with numerical canaries."""
import hashlib
import importlib.util
import importlib.metadata
import json
import math
from pathlib import Path
import sys


REFERENCES=[
    # README's 0.99259007 matches the free base, despite its salt SMILES label.
    # Preserve salts in actual scoring; freeze both cases as distinct canaries.
    ('imatinib_freebase','CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5',0.99259007),
    ('imatinib_mesylate','CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5.CS(=O)(=O)O',0.9866372346878052),
    ('omeprazole','CC1=CN=C(C(=C1OC)C)CS(=O)C2=NC3=C(N2)C=C(C=C3)OC',0.9556329),
    ('morphine','CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5',0.0028359715),
]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(vendor):
    import numpy,scipy,sklearn,xgboost
    from rdkit import Chem,rdBase
    versions={name:mod.__version__ for name,mod in [('numpy',numpy),('scipy',scipy),('sklearn',sklearn),('xgboost',xgboost)]}
    expected=dict(numpy='1.26.4',scipy='1.11.4',sklearn='1.3.2',xgboost='1.0.2')
    if versions!=expected:raise RuntimeError('Use the dedicated RA environment; versions='+str(versions))
    vendor=Path(vendor).resolve()
    provenance=json.loads((vendor/'provenance.json').read_text(encoding='utf-8'))
    for name,digest in provenance['files'].items():
        p=(vendor/name).resolve()
        if not p.is_relative_to(vendor) or sha(p)!=digest:raise RuntimeError('RAscore source/model checksum differs: '+name)
    source=vendor/'RAscore/RAscore_XGB.py'
    spec=importlib.util.spec_from_file_location('frozen_official_rascore_xgb',source)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    scorer=mod.RAScorerXGB(model_path=str(vendor/'RAscore/models/XGB_chembl_ecfp_counts/model.pkl'))
    scorer.xgb_model.set_params(n_jobs=1)
    scorer.xgb_model.get_booster().set_param({'nthread':1})
    results={}
    for name,smiles,expected_value in REFERENCES:
        value=float(scorer.predict(smiles))
        if not math.isfinite(value) or not math.isclose(value,expected_value,rel_tol=0,abs_tol=2e-6):
            raise RuntimeError(f'Official RA reference differs: {name} expected={expected_value}, actual={value}')
        results[name]=value
    auxiliary={name:importlib.metadata.version(name) for name in ('Pillow','joblib','threadpoolctl')}
    env=dict(python_version=sys.version,rdkit_version=rdBase.rdkitVersion,dependencies=versions,auxiliary_dependencies=auxiliary,
             model='XGB_chembl_ecfp_counts',vendor_path=str(vendor),provenance=provenance,
             adapter_sha256=sha(__file__),reference_scores=results,
             fingerprint=dict(radius=3,useCounts=True,useFeatures=False,n_bins=2048,folding='sum by bit_id modulo 2048'),
             cpu_threads=1)
    return Chem,scorer,env
