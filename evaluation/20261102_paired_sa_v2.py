#!/usr/bin/env python
"""Score frozen single/double-block Vina exports on CPU, using sa_norm only."""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import signal

VERSION='paired-sa-norm-20261102-v2'
SCOPES={'single':('singleblock-vina-20261030-v1',7959,290),
        'double':('full-multisource-vina-20261005-v1',13593,294)}


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p,obj):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');tmp.replace(p)


def csvout(p,rows):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def safe(root,rel):
    p=(root/rel).resolve();require(p.is_relative_to(root),'Path outside dataset: '+rel);return p


def discover(root,version,explicit):
    if explicit:return Path(explicit).resolve()
    matches=[]
    for p in sorted(Path(root).glob('*/dataset_manifest.json')):
        try:d=read(p)
        except (OSError,ValueError):continue
        if d.get('version')==version and d.get('status')=='complete':matches.append(p.parent.resolve())
    require(len(matches)==1,'Expected exactly one '+version+' dataset under '+str(root)+'; found '+str(matches)+'. Specify --single-dir/--double-dir explicitly.')
    return matches[0]


def count_value(value):
    # Double-block exporter retains CSV counts as strings; single-block uses ints.
    # Reject fractional, negative and boolean values rather than truncating them.
    require(type(value) is int or (isinstance(value,str) and value.isascii() and value.isdigit()),
            'Invalid nonnegative integer count: '+repr(value))
    result=int(value);require(result>=0,'Negative count: '+repr(value))
    return result


def validate(root,scope,expected=None):
    d=read(root/'dataset_manifest.json');version,nprod,nsrc=expected or SCOPES[scope]
    require(d['version']==version and d['status']=='complete','Unknown/incomplete dataset')
    jobs=d['jobs'];ps={p['pocket']:p for p in d['pockets']}
    controls={j['id']:j for j in jobs if j['role']=='source'}
    products=[j for j in jobs if j['role']=='generated']
    require(len(jobs)==len({j['id'] for j in jobs})==d['n_tasks']==nprod+nsrc,'Duplicate/task count mismatch')
    require(len(controls)==d['n_source']==nsrc and len(products)==d['n_generated']==nprod,'Product/source count mismatch')
    require(len(ps)==len(d['pockets'])==d['n_pockets'],'Pocket count mismatch')
    require(len({(j['pocket'],j['smiles']) for j in products})==nprod,'Duplicate product identity')
    counts=Counter(j['pocket'] for j in products)
    for pid,v in ps.items():
        expected_count=count_value(v['n_unique_valid'])
        require(counts[pid]==expected_count,
                f'{scope}: Per-pocket counts differ: {pid}; manifest={expected_count}, actual={counts[pid]}')
    files=d['files'];seen=set()
    for j in jobs:
        pid=j['pocket'];source=controls.get(j['source_task_id'])
        require(pid in ps and j['id']==f"{pid}/{j['role']}/{j['mol_index']}",'Invalid task identity')
        require(source and source['pocket']==pid and source['source_index']==j['source_index'] and
                source['mol_index']==source['source_index'] and source['source_task_id']==source['id'],'Source binding differs')
        rel=j['sdf'];require(rel in files and rel not in seen,'Missing/duplicate SDF reference');seen.add(rel)
        require(sha(safe(root,rel))==files[rel],'Frozen SDF checksum differs: '+rel)
        if j['role']=='generated':
            flags=('single_anchor_connected','no_severe_clash') if scope=='single' else ('bridge_success','bridge_no_severe_clash')
            require(all(j[k] is True for k in flags),'Unexpected product selection')
    require({j['source_task_id'] for j in products}==set(controls),'Unreferenced source controls')
    actual={p.relative_to(root).as_posix() for folder in ('sources','generated') for p in (root/folder).rglob('*.sdf')}
    require(actual==seen,'Extra/missing SDF files')
    return d


def engine(script,sascorer_dir):
    # Reuse the user's installed loader; do not call its multi-metric function,
    # which also calculates unrelated properties and silently swallows errors.
    spec=importlib.util.spec_from_file_location('installed_druglikeness',script)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    scorer=mod.import_sascorer(sascorer_dir)
    from rdkit import Chem,rdBase
    scorer.readFragmentScores()
    check=scorer.calculateScore(Chem.MolFromSmiles('CCO'))
    require(math.isfinite(check),'SA scorer preflight failed')
    model=Path(scorer.__file__).resolve();fp=model.parent/'fpscores.pkl.gz'
    require(fp.exists(),'Missing SA fragment weights: '+str(fp))
    return Chem,scorer,dict(rdkit_version=rdBase.rdkitVersion,loader_path=str(script),loader_sha256=sha(script),
        sascorer_path=str(model),sascorer_sha256=sha(model),fragment_weights_path=str(fp),fragment_weights_sha256=sha(fp))


def score(Chem,scorer,content):
    try:
        mols=list(Chem.ForwardSDMolSupplier(io.BytesIO(content),sanitize=True,removeHs=True))
        require(len(mols)==1 and mols[0] is not None,'Expected one valid molecule in SDF')
        mol=Chem.RemoveHs(mols[0]);require(mol.GetNumHeavyAtoms()>0,'No heavy atoms')
        value=float(scorer.calculateScore(mol));require(math.isfinite(value),'Nonfinite SA result')
        normalized=float(min(max((10.-value)/9.,0.),1.))
        return dict(status='ok',sa_norm=normalized,scored_smiles=Chem.MolToSmiles(mol,isomericSmiles=True),error='')
    except MemoryError:raise
    except Exception as exc:return dict(status='failed',sa_norm=None,scored_smiles='',error=type(exc).__name__+': '+str(exc))


def summarize(rows):
    good=[r for r in rows if r['pair_status']=='ok'];ds=[r['delta_sa_norm'] for r in good]
    return dict(n_products=len(rows),n_paired=len(good),n_unscored=len(rows)-len(good),
        mean_source_sa_norm=statistics.mean(r['source_sa_norm'] for r in good) if good else None,
        mean_product_sa_norm=statistics.mean(r['product_sa_norm'] for r in good) if good else None,
        mean_delta_sa_norm=statistics.mean(ds) if ds else None,median_delta_sa_norm=statistics.median(ds) if ds else None,
        n_improved=sum(x>0 for x in ds),n_equal=sum(x==0 for x in ds),n_worse=sum(x<0 for x in ds),
        fraction_improved_paired=sum(x>0 for x in ds)/len(ds) if ds else None,
        fraction_not_worse_paired=sum(x>=0 for x in ds)/len(ds) if ds else None,
        fraction_improved_all_products=sum(x>0 for x in ds)/len(rows) if rows else None)


def reports(out,scope,d,records):
    lookup={r['id']:r for r in records};pairs=[]
    for j in d['jobs']:
        if j['role']!='generated':continue
        product=lookup[j['id']];source=lookup[j['source_task_id']]
        ok=product['status']==source['status']=='ok';delta=product['sa_norm']-source['sa_norm'] if ok else None
        pairs.append(dict(scope=scope,pocket=j['pocket'],product_id=j['id'],source_task_id=j['source_task_id'],
            source_index=j['source_index'],job_id=j['job_id'],generation_smiles=j['smiles'],
            source_sa_norm=source['sa_norm'],product_sa_norm=product['sa_norm'],delta_sa_norm=delta,
            improved=delta>0 if ok else None,not_worse=delta>=0 if ok else None,pair_status='ok' if ok else 'unscored',
            source_status=source['status'],product_status=product['status'],source_error=source['error'],product_error=product['error']))
    pocketrows=[dict(scope=scope,pocket=p['pocket'],**summarize([r for r in pairs if r['pocket']==p['pocket']])) for p in d['pockets']]
    result=dict(scope=scope,**summarize(pairs),n_pockets=len(pocketrows),n_productive_pockets=sum(r['n_products']>0 for r in pocketrows),
        n_source_controls=d['n_source'],n_failed_molecule_tasks=sum(r['status']=='failed' for r in records),
        mean_of_pocket_mean_deltas=statistics.mean(r['mean_delta_sa_norm'] for r in pocketrows if r['n_paired']) if any(r['n_paired'] for r in pocketrows) else None)
    csvout(out/(scope+'_molecules.csv'),records);csvout(out/(scope+'_pairs.csv'),pairs);csvout(out/(scope+'_pockets.csv'),pocketrows)
    write(out/(scope+'_summary.json'),result);return result


def run(a):
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    out=Path(a.out_dir).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=out/'.run.lock';fd=os.open(str(lock),os.O_WRONLY|os.O_CREAT|os.O_EXCL);os.write(fd,str(os.getpid()).encode());os.close(fd)
    db=None
    try:
        write(out/'status.json',dict(status='validating',pid=os.getpid()))
        Chem,scorer,env=engine(Path(a.scorer_script).resolve(),a.sascorer_dir)
        roots={s:discover(a.search_root,v[0],getattr(a,s+'_dir')) for s,v in SCOPES.items()}
        require(all(out!=p and not out.is_relative_to(p) for p in roots.values()),'Output must be separate from input datasets')
        datasets={s:validate(p,s) for s,p in roots.items()}
        require(all(d['n_pockets']==93 for d in datasets.values()),'Expected all 93 pockets')
        require({p['pocket'] for p in datasets['single']['pockets']}=={p['pocket'] for p in datasets['double']['pockets']},'Different benchmark scopes')
        plan=dict(version=VERSION,script_sha256=sha(__file__),environment=env,
            datasets={s:dict(path=str(p),manifest_sha256=sha(p/'dataset_manifest.json')) for s,p in roots.items()},
            formula='clip((10-sascorer.calculateScore(RemoveHs(SDF_mol)))/9,0,1)',delta='product minus own source; positive is improvement')
        manifest=out/'run_manifest.json'
        if manifest.exists():require(read(manifest)==plan,'Resume inputs/code/scorer/environment changed')
        else:
            require(not (out/'scores.sqlite').exists(),'Untracked score cache');write(manifest,plan)
        db=sqlite3.connect(out/'scores.sqlite');db.execute('CREATE TABLE IF NOT EXISTS scores(scope TEXT,id TEXT,payload TEXT,PRIMARY KEY(scope,id))');db.commit()
        total=sum(len(d['jobs']) for d in datasets.values());completed=0;summaries=[]
        for scope,d in datasets.items():
            records=[];root=roots[scope]
            for j in d['jobs']:
                content=safe(root,j['sdf']).read_bytes();digest=hashlib.sha256(content).hexdigest()
                require(digest==d['files'][j['sdf']],'SDF changed during scoring')
                cached=db.execute('SELECT payload FROM scores WHERE scope=? AND id=?',(scope,j['id'])).fetchone()
                if cached:
                    result=json.loads(cached[0]);require(result['sdf_sha256']==digest,'Cached input differs')
                else:
                    result=dict(scope=scope,id=j['id'],pocket=j['pocket'],role=j['role'],source_index=j['source_index'],
                        source_task_id=j['source_task_id'],sdf=j['sdf'],sdf_sha256=digest,**score(Chem,scorer,content))
                    db.execute('INSERT INTO scores VALUES(?,?,?)',(scope,j['id'],json.dumps(result,allow_nan=False)));db.commit()
                records.append(result);completed+=1
                if completed%500==0 or completed==total:
                    write(out/'status.json',dict(status='running',pid=os.getpid(),completed=completed,total=total,scope=scope))
                    print(f'Scored {completed}/{total}',flush=True)
            require(sha(root/'dataset_manifest.json')==plan['datasets'][scope]['manifest_sha256'],'Manifest changed')
            summaries.append(reports(out,scope,d,records))
        csvout(out/'comparison_summary.csv',summaries)
        failed=sum(r['n_failed_molecule_tasks'] for r in summaries)
        write(out/'status.json',dict(status='complete_with_failures' if failed else 'complete',completed=completed,total=total,n_failed=failed,pid=os.getpid()))
        show_status(out)
    except BaseException as exc:
        write(out/'status.json',dict(status='failed',error=str(exc),pid=os.getpid()));raise
    finally:
        if db:db.close()
        lock.unlink()


def show_status(out):
    out=Path(out);q=out/'status.json'
    print(json.dumps(read(q),ensure_ascii=False) if q.exists() else 'Not started')
    if q.exists() and read(q)['status'].startswith('complete'):
        for scope in SCOPES:
            r=read(out/(scope+'_summary.json'))
            print(json.dumps({k:r[k] for k in ('scope','n_products','n_paired','n_unscored','median_delta_sa_norm','fraction_improved_paired')},ensure_ascii=False))


def interrupted(signum,frame):raise KeyboardInterrupt('Stopped by signal '+str(signum))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scorer-script',default='/nvme/zhaosh/code/druglikeness_eval/score_druglikeness.py')
    p.add_argument('--sascorer-dir');p.add_argument('--search-root',default='/nvme/zhaosh/runs')
    p.add_argument('--single-dir');p.add_argument('--double-dir');p.add_argument('--out-dir',default='/nvme/zhaosh/runs/paired_sa_v2_20261102')
    p.add_argument('--status',action='store_true');a=p.parse_args()
    if a.status:show_status(a.out_dir)
    else:
        signal.signal(signal.SIGTERM,interrupted)
        run(a)


if __name__=='__main__':main()
