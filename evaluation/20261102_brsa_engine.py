"""Frozen upstream BR-SAScore 0.1.1 scoring, without optional SVG imports.

The upstream constructor and calculateScore AST are executed unchanged.
Only unused visualization imports/method are omitted. Original source and license
are distributed byte-for-byte with the published default USPTO/eMolecules weights.
"""
import ast
import gzip
import hashlib
import json
import math
import pickle
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(vendor):
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors
    vendor=Path(vendor).resolve()
    provenance=json.loads((vendor/'provenance.json').read_text(encoding='utf-8'))
    if provenance['version']!='0.1.1':raise RuntimeError('Unexpected BR-SAScore version')
    for name,digest in provenance['files'].items():
        path=(vendor/name).resolve()
        if not path.is_relative_to(vendor) or sha(path)!=digest:
            raise RuntimeError('BR-SAScore source/weights checksum differs: '+name)
    source=vendor/'BRSAScore/BRSAScore.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    nodes=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in ('numBridgeheadsAndSpiro','numMacroAndMulticycle'):
            nodes.append(node)
        elif isinstance(node,ast.ClassDef) and node.name=='SAScorer':
            node.body=[n for n in node.body if isinstance(n,ast.FunctionDef) and n.name in ('__init__','calculateScore')]
            if {n.name for n in node.body}!={'__init__','calculateScore'}:raise RuntimeError('Unexpected scoring API')
            nodes.append(node)
    if len(nodes)!=3:raise RuntimeError('Unexpected upstream source structure')

    def resource_filename(package,relative):
        if package!='BRSAScore' or relative!='pickle/BRScores_uspto_emolecules.pkl.gz':
            raise RuntimeError('Only the frozen default weights are supported')
        return str(vendor/package/relative)

    namespace=dict(math=math,pickle=pickle,gzip=gzip,Chem=Chem,rdMolDescriptors=rdMolDescriptors,
                   resource_filename=resource_filename)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),namespace)
    scorer=namespace['SAScorer'](reaction_from='uspto',buildingblock_from='emolecules',
                               frag_penalty=-6.0,complexity_buffer=1.0)
    result,_=scorer.calculateScore('CC(OC1=CC=CC=C1C(O)=O)=O')
    normalized=(10.-result)/9.
    if not math.isclose(normalized,0.8789047205405656,abs_tol=1e-10,rel_tol=0):
        raise RuntimeError('BR-SAScore aspirin reference differs: '+str(normalized))
    import sys
    environment=dict(rdkit_version=rdBase.rdkitVersion,python_version=sys.version,
        package='BRSAScore',package_version='0.1.1',reaction_from='uspto',buildingblock_from='emolecules',
        frag_penalty=-6.0,complexity_buffer=1.0,upstream_output='1..10, lower is better',
        adapter_sha256=sha(__file__),vendor_path=str(vendor),provenance=provenance,
        aspirin_brsa_norm=normalized)
    return Chem,scorer,environment
