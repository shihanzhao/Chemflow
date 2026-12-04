#!/usr/bin/env python
"""Independent single eligible BRICS block replacement; CPU prepare / GPU run."""
import argparse
from collections import Counter
from contextlib import closing
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
sys.path.insert(0,str(ROOT/'CovaGen_uncond_cond/training'))
F=importlib.import_module('20261002_multianchor_full')
VERSION='singleblock-20261030-v1'


def hashes():
    return dict(F.hashes(), **{str(Path(__file__).relative_to(ROOT)):F.digest(__file__)})


def selection(C,mol,criteria):
    from rdkit.Chem import BRICS
    if len(C.Chem.GetMolFrags(mol))!=1:return None,'disconnected_source'
    if not list(BRICS.FindBRICSBonds(mol)):return None,'no_brics_cut_no_free_region'
    parts=C.AS.brics_atom_components(mol)
    eligible=[p for p in parts if criteria['frag_min_atoms']<=len(p)<=criteria['frag_max_atoms']]
    if len(eligible)!=1:return None,'eligible_count_'+str(len(eligible))
    ids=sorted(eligible[0]);chosen=set(ids)
    boundary=[(i,b.GetOtherAtomIdx(i)) for i in ids for b in mol.GetAtomWithIdx(i).GetBonds()
              if b.GetOtherAtomIdx(i) not in chosen]
    # Single port protocol: do not silently collapse several source attachments.
    if len(boundary)!=1:return dict(ids=ids,parts=parts,boundary=boundary),'single_eligible_multiple_boundary_bonds'
    return dict(ids=ids,parts=parts,boundary=boundary),'selected'


def single_context(C):
    original=C.G
    def validate(entry):
        F.require(len(entry['frags'])==1 and entry['n_free']>0 and entry['k']>0,'Expected one anchor and positive free region')
        templates=original.ordered_templates(entry)
        fr=entry['frags'][0];F.require(len(fr['iface_local'])==1,'Expected single attachment port')
        port=fr['iface_local'][0]
        F.require(0<=port<entry['k'],'Port outside anchor')
        F.require(entry['external_bond_order_capacity']=={str(i):float(i==port) for i in range(entry['k'])},'Invalid single-port capacity')
        return templates,[port]
    def reconstruct(xyz,nums,entry,templates=None):
        checked=validate(entry)[0]
        return original.reconstruct(xyz,nums,entry,checked)
    def judge(mol,entry):
        templates,ports=validate(entry);k=entry['k'];template=templates[0]
        F.require(mol.GetNumAtoms()==k+entry['n_free'] and len(C.Chem.GetMolFrags(mol))==1,'Single-anchor graph disconnected or atom count changed')
        F.require([a.GetAtomicNum() for a in mol.GetAtoms()][:k]==[a.GetAtomicNum() for a in template.GetAtoms()],'Single anchor elements changed')
        F.require({p:v for p,v in original.bond_signature(mol).items() if p[1]<k}==original.bond_signature(template),'Single anchor bonds changed')
        for i,a in enumerate(template.GetAtoms()):
            b=mol.GetAtomWithIdx(i)
            F.require((a.GetFormalCharge(),a.GetIsAromatic(),a.GetChiralTag())==(b.GetFormalCharge(),b.GetIsAromatic(),b.GetChiralTag()),'Single anchor properties changed')
        F.require(C.np.max(C.np.abs(mol.GetConformer().GetPositions()[:k]-C.np.asarray(entry['frags'][0]['xyz'])))<=1e-3,'Single anchor moved')
        external=[(i,b.GetOtherAtomIdx(i),b.GetBondTypeAsDouble()) for i in range(k)
                  for b in mol.GetAtomWithIdx(i).GetBonds() if b.GetOtherAtomIdx(i)>=k]
        F.require(len(external)==1 and external[0][0]==ports[0] and external[0][2]==1.,'Single anchor attachment changed')
        # Compatibility field consumed by the frozen process_unit; here it means
        # one anchored core connected to the entire free region, not two-end bridging.
        return dict(bridge_success=True,single_anchor_connected=True)
    return SimpleNamespace(**{**vars(C),'G':SimpleNamespace(validate_entry=validate,reconstruct=reconstruct,GraphReject=original.GraphReject),
        'V':SimpleNamespace(**{**vars(C.V),'judge_bridge':judge})})


def source_entry(C,mol,selected,pid,idx,snapshot):
    ids=selected['ids'];entry=C.V.entry_for(mol,[ids],f'{pid}#read_index={idx}')
    entry.update(k=len(ids),n_free=mol.GetNumAtoms()-len(ids),source_index=idx,
        source_snapshot=str(snapshot),source_md5=C.V.md5(snapshot))
    fragment,mapping=C.R.fragment_from_source(mol,ids)
    port=mapping[selected['boundary'][0][0]]
    q=dict(status='ok',mol=fragment,fp=C.R.FPMaker()(fragment)[1],smiles=C.Chem.MolToSmiles(fragment),
        iface=port,source_ids=ids,source_entry=entry['frags'][0],size=len(ids),bonds=fragment.GetNumBonds())
    return entry,q


def validate_inputs(plan):
    F.require(plan['scripts']==hashes(),'Code drift: keep the frozen runtime')
    for path,digest in plan['input_hashes'].items():F.require(F.digest(path)==digest,'Input drift: '+path)


def prepare(args):
    C=F.chemistry();single=single_context(C);work=Path(args.work_dir).resolve()
    baseline=Path(args.baseline_work).resolve();old=F.read_json(baseline/'prepare_manifest.json')
    F.require(work!=baseline and not work.is_relative_to(baseline),'Use an independent work directory')
    F.require(old['version']=='multianchor-full-20261002-v1' and old['status']=='complete' and old['scripts']==F.hashes(),'Not the frozen successful baseline')
    F.require(old['rdkit_version']==C.rdkit.__version__,'RDKit differs from baseline')
    F.require(all(old['gate_plan'][k]=='off' for k in ('source_mode','second_mode')),'Unexpected druglike gate')
    index=Path(old['index_dir']);im=F.read_json(index/'index_manifest.json')
    F.require(im['status']=='complete' and im['scripts']==F.hashes() and im['rdkit_version']==C.rdkit.__version__,'Incompatible stock index')
    inputs=dict(old['source_files_sha256']);inputs[str(baseline/'prepare_manifest.json')]=F.digest(baseline/'prepare_manifest.json')
    inputs[str(index/'catalog.sqlite')]=im['database_sha256'];inputs[str(index/'index_manifest.json')]=old['index_manifest_sha256']
    source=Path(old['source_run']);rows,_=C.V.read_source_summary(source)
    F.require({r['pocket_id']:int(r['num_valid']) for r in rows}=={p:v['n_source'] for p,v in old['pockets'].items()},'Source summary changed')
    for path in source.glob('results_summary*.csv'):inputs[str(path.resolve())]=F.digest(path)
    plan=dict(version=VERSION,scripts=hashes(),rdkit_version=C.rdkit.__version__,input_hashes=inputs,
        criteria=old['criteria'],benchmark_root=old['benchmark_root'],pockets=old['pockets'],
        source_run=str(source),expected_source_records=sum(p['n_source'] for p in old['pockets'].values()),
        protocol='exactly one size-eligible BRICS component; one source boundary bond; fixed source n_free; 20 samples per job')
    validate_inputs(plan);work.mkdir(parents=True,exist_ok=True)
    with F.lock(work/'.single.lock'):
        config=work/'config.json'
        if config.exists():F.require(F.read_json(config)==plan,'Existing preparation configuration differs')
        else:F.write_json(config,plan)
        with closing(F.connect(work/'jobs.sqlite')) as db,closing(F.connect(index/'catalog.sqlite',True)) as cat:
            db.executescript('CREATE TABLE IF NOT EXISTS sources(pocket TEXT,source_index INTEGER,status TEXT,detail TEXT,PRIMARY KEY(pocket,source_index)); CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,pocket TEXT,source_index INTEGER,entry TEXT);')
            F.write_json(work/'status.json',dict(status='preparing'))
            for pid,pocket in plan['pockets'].items():
                geometry=C.V.pocket_arrays(pocket['pdb_path'])
                for idx,(mol,status) in enumerate(C.V.source_mol_records(source/pid,pocket['n_source'])):
                    if db.execute('SELECT 1 FROM sources WHERE pocket=? AND source_index=?',(pid,idx)).fetchone():continue
                    selected=None;detail={};jobs=[]
                    if status=='ok':selected,status=selection(C,mol,plan['criteria'])
                    if selected:detail.update(n_brics=len(selected['parts']),anchor_atoms=selected['ids'],boundary=selected['boundary'])
                    if status=='selected':
                        snap=work/'sources'/pid/f'source_{idx:04d}.sdf';snap.parent.mkdir(parents=True,exist_ok=True)
                        data=C.Chem.MolToMolBlock(mol)+'\n$$$$\n'
                        if snap.exists():F.require(snap.read_text(encoding='utf-8')==data,'Source snapshot drift')
                        else:snap.write_text(data,encoding='utf-8')
                        entry,q=source_entry(C,mol,selected,pid,idx,snap)
                        hits,counts=F.placed_all(C,cat,q,geometry,plan['criteria'],C.R.FPMaker())
                        detail['placement_counts']=counts;detail['n_free_source']=entry['n_free']
                        rejected=Counter()
                        for hit in hits:
                            e=C.R.substituted_entry(entry,[hit]);total=e['k']+e['n_free']
                            if not 6<=total<=60:rejected['budget_out_of_range']+=1;continue
                            # Reject known unsupported graph mappings; never turn resource failures into chemistry failures.
                            try:single.G.validate_entry(e)
                            except RuntimeError as exc:
                                if str(exc) not in ('Missing or truncated atom-order graph mapping',
                                    'SMILES/spec graph or declared stereochemistry does not match coordinates',
                                    'Ambiguous spec mapping of charge, hydrogen or stereochemistry'):
                                    raise
                                rejected['template_rejected:'+str(exc)]+=1;continue
                            e['building_blocks'][0].update(catalog_core_id=hit['catalog_core_id'],catalog_aliases=hit['catalog_aliases'])
                            jobs.append((F.key([pid,e]),pid,idx,F.dumps(e)))
                        detail.update(rejected=dict(rejected),n_jobs=len(jobs))
                    with db:
                        db.executemany('INSERT OR IGNORE INTO jobs VALUES(?,?,?,?)',jobs)
                        db.execute('INSERT INTO sources VALUES(?,?,?,?)',(pid,idx,status,F.dumps(detail)))
                F.write_json(work/'status.json',dict(status='preparing',last_pocket=pid,
                    sources=db.execute('SELECT count(*) FROM sources').fetchone()[0],jobs=db.execute('SELECT count(*) FROM jobs').fetchone()[0]))
            F.require(db.execute('SELECT count(*) FROM sources').fetchone()[0]==plan['expected_source_records'],'Source denominator mismatch')
            unresolved=sum(json.loads(r[0]).get('placement_counts',{}).get('mcs_timeout_unresolved',0) for r in db.execute('SELECT detail FROM sources'))
        validate_inputs(plan)
        F.write_json(work/'prepared.json',dict(status='complete',jobs_sha256=F.digest(work/'jobs.sqlite'),
            config_sha256=F.digest(config),mcs_timeout_unresolved=unresolved,
            snapshots={str(p):F.digest(p) for p in (work/'sources').glob('*/source_*.sdf')}))
        F.write_json(work/'status.json',dict(status='prepared',mcs_timeout_unresolved=unresolved))
    report(args)


def run(args):
    work=Path(args.work_dir).resolve();plan=F.read_json(work/'config.json');done=F.read_json(work/'prepared.json')
    F.require(done['status']=='complete' and done['mcs_timeout_unresolved']==0,'Preparation incomplete or unresolved MCS')
    F.require(F.digest(work/'config.json')==done['config_sha256'] and F.digest(work/'jobs.sqlite')==done['jobs_sha256'],'Prepared plan/jobs drift')
    validate_inputs(plan)
    for path,digest in done['snapshots'].items():F.require(F.digest(path)==digest,'Snapshot drift')
    F.require(args.gpu in ('5','6','7'),'Use an authorized GPU 5, 6 or 7')
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    C=single_context(F.chemistry());F.require(C.rdkit.__version__==plan['rdkit_version'],'RDKit changed')
    runtime=dict(version=VERSION,prepared_sha=F.digest(work/'prepared.json'),scripts=hashes(),
        ckpt=str(Path(args.ckpt).resolve()),ckpt_sha256=F.digest(args.ckpt),seed=42,
        clash_scale=plan['criteria']['clash_scale'],samples_per_job=20,batch_size=10,
        sampling=dict(sigma_init=1.,n_steps=50,solver='heun'))
    with F.lock(work/'.single.lock'):
        rp=work/'runtime.json'
        if rp.exists():F.require(F.read_json(rp)==runtime,'GPU runtime drift')
        else:F.write_json(rp,runtime)
        with closing(F.connect(work/'jobs.sqlite',True)) as jobs,closing(F.connect(work/'results.sqlite')) as results:
            F.results_schema(results)
            count=jobs.execute('SELECT count(*) FROM jobs').fetchone()[0]
            F.require(count>0,'No prepared single-block jobs')
            provider=F.make_provider(C,runtime,plan);geometry={}
            for job in jobs.execute('SELECT * FROM jobs ORDER BY pocket,source_index,id'):
                pid=job['pocket'];e=json.loads(job['entry'])
                if pid not in geometry:geometry[pid]=C.V.pocket_arrays(plan['pockets'][pid]['pdb_path'])
                for batch in (0,1):
                    F.process_unit(C,results,job,e,{'pass':1,'batch':batch,'n_requested':10},provider,runtime,geometry[pid])
                F.write_json(work/'status.json',dict(status='gpu_running',last_pocket=pid,
                    completed_units=results.execute("SELECT count(*) FROM units WHERE state='complete'").fetchone()[0],total_units=count*2))
            F.require(results.execute("SELECT count(*) FROM units WHERE state='complete'").fetchone()[0]==count*2,'Unfinished sampling units')
        F.write_json(work/'status.json',dict(status='complete'))
    report(args)


def report(args):
    work=Path(args.work_dir).resolve();plan=F.read_json(work/'config.json');pockets=[]
    results=F.connect(work/'results.sqlite',True) if (work/'results.sqlite').exists() else None
    try:
        with closing(F.connect(work/'jobs.sqlite',True)) as jobs:
            reasons=dict(jobs.execute('SELECT status,count(*) FROM sources GROUP BY status'))
            for pid in plan['pockets']:
                nj=jobs.execute('SELECT count(*) FROM jobs WHERE pocket=?',(pid,)).fetchone()[0]
                raw=unique=accepted=0;statuses={}
                if results:
                    raw=results.execute('SELECT coalesce(sum(n_requested),0) FROM units WHERE pocket=? AND raw IS NOT NULL',(pid,)).fetchone()[0]
                    unique=results.execute('SELECT count(*) FROM products WHERE pocket=?',(pid,)).fetchone()[0]
                    statuses=dict(results.execute('SELECT graph_status,count(*) FROM samples WHERE pocket=? GROUP BY graph_status',(pid,)))
                    accepted=statuses.get('accepted',0)
                pockets.append(dict(pocket=pid,n_jobs=nj,n_raw=raw,n_unique=unique,n_accepted=accepted,status_counts=statuses))
        out=dict(version=VERSION,status=F.read_json(work/'status.json'),n_pockets=len(pockets),source_counts=reasons,
            n_jobs=sum(r['n_jobs'] for r in pockets),n_raw=sum(r['n_raw'] for r in pockets),
            n_unique=sum(r['n_unique'] for r in pockets),n_pockets_with_products=sum(r['n_unique']>0 for r in pockets),pockets=pockets)
        F.write_json(work/'report.json',out)
        print(F.dumps({k:v for k,v in out.items() if k not in ('pockets','source_counts')}),flush=True)
        print('Source selection:',F.dumps(reasons),flush=True)
    finally:
        if results:results.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for cmd in ('prepare','run','report','status'):
        a=sub.add_parser(cmd);a.add_argument('--work-dir',required=True)
        if cmd=='prepare':a.add_argument('--baseline-work',required=True)
        if cmd=='run':
            a.add_argument('--gpu',default='5');a.add_argument('--ckpt',default='/nvme/zhaosh/runs/flow_v2_spindr_10A/final_step_00700000.pt')
    args=p.parse_args()
    if args.command=='status':
        path=Path(args.work_dir)/'status.json'
        print(F.dumps(F.read_json(path)) if path.exists() else 'No status yet; check preparation log/PID (initial hash verification may be running).')
        return
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
    if args.command=='prepare':os.environ['CUDA_VISIBLE_DEVICES']=''
    globals()[args.command](args)


if __name__=='__main__':main()
