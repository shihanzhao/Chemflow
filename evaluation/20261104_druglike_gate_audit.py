"""Apply production tier-0 druglike gate to all frozen scored products, on CPU."""
import argparse,ast,collections,csv,hashlib,json,statistics,sys
from pathlib import Path
from types import SimpleNamespace
from rdkit import Chem,rdBase
from rdkit.Chem import QED
ROOT=Path(__file__).resolve().parents[1]
METRICS=('sa_norm','brsa_norm','rascore','route_found')
PARAMS=dict(require_rings=0,require_aromatic=1,max_alerts=0)
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def table(p,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load_gate():
    p=ROOT/'CovaGen_uncond_cond/training/optdiffusion/run_benchmark.py'
    tree=ast.parse(p.read_text(encoding='utf-8-sig'))
    nodes=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in ('gate_criteria','passes_druglike_gate')) or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_TIER_INF' for t in n.targets))]
    require(len(nodes)==3,'Production gate definitions changed')
    env={'Chem':Chem};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),env)
    require(env['gate_criteria'](SimpleNamespace(**PARAMS),0)==(0,1,0),'Tier-0 criteria mismatch')
    return env['passes_druglike_gate'],dict(path=str(p),sha256=sha(p),extracted_ast_sha256=hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[])).encode()).hexdigest())
def judge(smi,gate):
    m=Chem.MolFromSmiles(smi)
    require(m is not None,'Input scored SMILES cannot be read')
    # Use the authoritative function for the decision, independently expose reasons.
    passed=bool(gate(m,SimpleNamespace(**PARAMS),0))
    m=Chem.RemoveHs(m);Chem.SanitizeMol(m)
    aromatic=sum(all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r) for r in m.GetRingInfo().AtomRings())
    alerts=int(QED.properties(m).ALERTS)
    require(passed==(aromatic>=1 and alerts==0),'Gate decision/diagnostic mismatch')
    return dict(gate_pass=passed,gate_aromatic_rings=aromatic,gate_alerts=alerts,
                gate_reason='pass' if passed else 'aromatic_and_alerts' if aromatic<1 and alerts>0 else 'aromatic' if aromatic<1 else 'alerts')
def run(a):
    base=Path(a.analysis_dir);out=Path(a.out_dir)
    require(not out.exists(),'Output directory exists; preserve it and use a new --out-dir')
    audit=read(base/'audit.json');require(audit['status']=='complete' and audit['n_products']==21552,'Incomplete input analysis')
    match=audit['rdkit_version']==rdBase.rdkitVersion
    require(match or a.allow_version_mismatch,'Use the same RDKit as the 66 analysis: '+audit['rdkit_version'])
    paths=[base/n for n in ['paired_features.csv','pocket_coverage.csv','audit.json']]
    hashes={str(p):sha(p) for p in paths}
    with paths[0].open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    require(len(rows)==21552 and len({(r['scope'],r['product_id']) for r in rows})==21552,'Product count/identity differs')
    gate,provenance=load_gate();cache={}
    out.mkdir(parents=True);dump(out/'progress.json',dict(status='running',completed=0,total=len(rows)))
    for i,r in enumerate(rows):
        for role in ('source','product'):
            smi=r[role+'_scored_smiles']
            if smi not in cache:cache[smi]=judge(smi,gate)
            r.update({role+'_'+k:v for k,v in cache[smi].items()})
        for metric in METRICS:
            for prefix in ('source_','product_','delta_'):r[prefix+metric]=float(r[prefix+metric])
            require(abs(r['product_'+metric]-r['source_'+metric]-r['delta_'+metric])<1e-10,'Pair delta differs')
        if (i+1)%1000==0:dump(out/'progress.json',dict(status='running',completed=i+1,total=len(rows)))
    with paths[1].open(encoding='utf-8-sig',newline='') as f:coverage=list(csv.DictReader(f))
    summary=[];pockets=[]
    for scope,n in [('single',7959),('double',13593)]:
        g=[r for r in rows if r['scope']==scope];require(len(g)==n,'Scope count differs')
        ids=sorted({r['pocket'] for r in coverage if r['scope']==scope});require(len(ids)==93,'Missing zero-product pockets')
        for label in ('all','product_gate','both_gate'):
            h=[r for r in g if label=='all' or (r['product_gate_pass'] and (label=='product_gate' or r['source_gate_pass']))]
            counts=collections.Counter(r['pocket'] for r in h)
            z=dict(scope=scope,selection=label,n_all=n,n_kept=len(h),retained_fraction=len(h)/n,n_pockets=len(counts),n_sources=len({r['source_task_id'] for r in h}),n_pockets_at_least100=sum(v>=100 for v in counts.values()))
            for metric in METRICS:
                v=[r['delta_'+metric] for r in h]
                z[metric+'_mean_delta']=statistics.mean(v) if v else None
                z[metric+'_median_delta']=statistics.median(v) if v else None
                z[metric+'_fraction_improved']=sum(x>0 for x in v)/len(v) if v else None
                for grouping,col in [('source_equal','source_task_id'),('pocket_equal','pocket')]:
                    groups=collections.defaultdict(list)
                    for r in h:groups[r[col]].append(r['delta_'+metric])
                    z[metric+'_'+grouping+'_delta']=statistics.mean(statistics.mean(x) for x in groups.values()) if groups else None
            for role in ('source','product'):z[role+'_solved_fraction']=statistics.mean(r[role+'_route_found'] for r in h) if h else None
            z['n_gained_route']=sum(r['delta_route_found']==1 for r in h);z['n_lost_route']=sum(r['delta_route_found']==-1 for r in h)
            summary.append(z)
            pockets.extend(dict(scope=scope,selection=label,pocket=p,n_kept=counts[p]) for p in ids)
    reasons={scope:dict(collections.Counter(r['product_gate_reason'] for r in rows if r['scope']==scope)) for scope in ('single','double')}
    for p in paths:require(sha(p)==hashes[str(p)],'Input changed during analysis')
    table(out/'all_products_gate.csv',rows);table(out/'gate_summary.csv',summary);table(out/'gate_pockets.csv',pockets)
    selected=[r for r in rows if r['product_gate_pass']]
    if selected:table(out/'selected_products.csv',selected)
    info=dict(status='complete',n_products=len(rows),rdkit_version=rdBase.rdkitVersion,input_rdkit_version=audit['rdkit_version'],runtime_matches_input=match,parameters=dict(PARAMS,tier=0),production_gate=provenance,input_sha256=hashes,script_sha256=sha(__file__),reasons=reasons,
              primary_selection='product_gate: source controls retained irrespective of their own gate. both_gate is a separately labelled sensitivity analysis.',
              interpretation='Post-generation topology filtering of existing deduplicated products; no resampling, no rescoring, no Vina filtering. Not an online gated generation experiment.')
    dump(out/'audit.json',info);dump(out/'progress.json',dict(status='complete',n_products=len(rows),n_selected=len(selected)))
    for r in summary:
        if r['selection']=='product_gate':print(json.dumps({k:r[k] for k in ('scope','n_kept','retained_fraction','n_pockets','sa_norm_mean_delta','brsa_norm_mean_delta','rascore_mean_delta','route_found_mean_delta')},ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis-dir',default='/nvme/zhaosh/runs/filter_audit_20261104/analysis');p.add_argument('--out-dir',default='/nvme/zhaosh/runs/druglike_gate_audit_20261104');p.add_argument('--allow-version-mismatch',action='store_true',help='Exploratory local check only; recorded explicitly')
    run(p.parse_args())
