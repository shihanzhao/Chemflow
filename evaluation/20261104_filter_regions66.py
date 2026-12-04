"""CPU-only read-only region audit of frozen successful single/double exports."""
import argparse,ast,csv,hashlib,importlib,importlib.util,io,itertools,json,os
from pathlib import Path
from typing import List
os.environ['CUDA_VISIBLE_DEVICES']=''
from rdkit import Chem,rdBase
from rdkit.Chem import BRICS
ROOT=Path(__file__).resolve().parents[1]

def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');t.replace(p)
def key(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()
def load_mol(path,expected):
    b=Path(path).read_bytes();require(hashlib.sha256(b).hexdigest()==expected,'SDF hash differs')
    ms=list(Chem.ForwardSDMolSupplier(io.BytesIO(b),sanitize=True,removeHs=True))
    require(len(ms)==1 and ms[0] is not None,'Unreadable SDF');return ms[0]

def functions(scripts):
    rel='CovaGen_uncond_cond/training/optdiffusion/anchor_sample.py'
    require(sha(ROOT/rel)==scripts[rel],'Frozen BRICS implementation differs')
    tree=ast.parse((ROOT/rel).read_text(encoding='utf-8-sig'))
    node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='brics_atom_components')
    env=dict(Chem=Chem,BRICS=BRICS,List=List)
    exec(compile(ast.Module(body=[node],type_ignores=[]),rel,'exec'),env)
    relg='CovaGen_uncond_cond/training/optdiffusion/anchor_graph_reconstruct.py'
    require(sha(ROOT/relg)==scripts[relg],'Frozen anchor graph implementation differs')
    spec=importlib.util.spec_from_file_location('audit_frozen_graph',ROOT/relg);g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    return env['brics_atom_components'],g

def source_picks(m,e,criteria,scope,brics):
    eligible=sorted((x for x in brics(m) if criteria['frag_min_atoms']<=len(x)<=criteria['frag_max_atoms']),key=lambda x:tuple(x))
    if scope=='single':require(len(eligible)==1,'Single source selection differs');picks=eligible
    else:
        pairs=list(itertools.combinations(eligible,2));idx=e['source_pair_index']
        require(0<=idx<len(pairs),'Invalid frozen pair index');picks=list(pairs[idx])
    aset=set().union(*map(set,picks))
    require(m.GetNumAtoms()-len(aset)==e['n_free'],'Frozen source free budget differs')
    for fr,pick in zip(e['frags'],picks):
        require(all(i is None or i in pick for i in fr['mapped_source_atom_idx']),'Mapped source atom outside original BRICS anchor')
    return aset

def region_features(m,anchored):
    free=set(range(m.GetNumAtoms()))-set(anchored);stereo={i for i,_ in Chem.FindMolChiralCenters(m,includeUnassigned=True)}
    rings=[set(r) for r in m.GetRingInfo().AtomRings()]
    junctions=[]
    for b in m.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        if (i in free)!=(j in free):junctions.append((j,i) if i in free else (i,j))
    r={}
    for label,ids in [('anchor',set(anchored)),('free',free)]:
        internal=[ring for ring in rings if ring<=ids]
        r.update({label+'_atoms':len(ids),label+'_stereo':len(stereo&ids),
          label+'_aromatic_atoms':sum(m.GetAtomWithIdx(i).GetIsAromatic() for i in ids),
          label+'_aromatic_rings':sum(all(m.GetAtomWithIdx(i).GetIsAromatic() for i in ring) for ring in internal),
          label+'_max_ring_size':max(map(len,internal),default=0)})
    r['cross_boundary_rings']=sum(bool(x&free) and bool(x&set(anchored)) for x in rings)
    r['free_degree4_carbons']=sum(m.GetAtomWithIdx(i).GetAtomicNum()==6 and m.GetAtomWithIdx(i).GetDegree()>=4 for i in free)
    r['free_oo_nn_bonds']=sum(b.GetBeginAtomIdx() in free and b.GetEndAtomIdx() in free and b.GetBeginAtom().GetAtomicNum()==b.GetEndAtom().GetAtomicNum() and b.GetBeginAtom().GetAtomicNum() in (7,8) for b in m.GetBonds())
    r['junction_count']=len(junctions);r['junction_free_stereo']=len({j for i,j in junctions}&stereo)
    r['junction_max_free_degree']=max((m.GetAtomWithIdx(j).GetDegree() for i,j in junctions),default=0)
    return r

def product_check(m,e,g):
    k=e['k'];require(m.GetNumAtoms()==k+e['n_free'],'Product atom budget differs')
    require(len(Chem.GetMolFrags(m))==1,'Disconnected product')
    expected={(min(a,b),max(a,b)):(name,bool(ar)) for a,b,name,ar in e['anchor_bonds']}
    actual={p:v for p,v in g.bond_signature(m).items() if p[1]<k}
    require(actual==expected,'Anchor internal bonds changed')
    templates=g.ordered_templates(e);off=0;ports=[];inferred=0
    for fr,t in zip(e['frags'],templates):
        for i,a in enumerate(t.GetAtoms()):
            b=m.GetAtomWithIdx(off+i)
            require((a.GetAtomicNum(),a.GetFormalCharge(),a.GetIsAromatic())==(b.GetAtomicNum(),b.GetFormalCharge(),b.GetIsAromatic()),'Anchor element/charge/aromatic property changed')
            inferred+=a.GetChiralTag()==Chem.ChiralType.CHI_UNSPECIFIED and b.GetChiralTag()!=Chem.ChiralType.CHI_UNSPECIFIED
            xyz=m.GetConformer().GetAtomPosition(off+i)
            require(max(abs(x-y) for x,y in zip((xyz.x,xyz.y,xyz.z),fr['xyz'][i]))<=1e-3,'Anchor coordinates differ')
        ports.extend(off+i for i in fr['iface_local']);off+=len(fr['elements'])
    external=[]
    for b in m.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx()
        if (i<k)!=(j<k):external.append((min(i,j),b.GetBondTypeAsDouble()))
    require(sorted(external)==sorted((i,1.) for i in ports),'Attachment positions/count/order differ')
    return inferred

def export(args):
    helper=importlib.import_module('20261102_paired_sa_v2');out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    require(not (out/'manifest.json').exists(),'Completed output exists; choose a new output directory')
    records=[];errors=[];provenance={}
    for scope,root in [('single',Path(args.single_dir)),('double',Path(args.double_dir))]:
        root=root.resolve();require(not out.resolve().is_relative_to(root),'Output must be outside frozen input')
        d=helper.validate(root,scope);manifest_sha=sha(root/'dataset_manifest.json')
        rel='provenance/used_jobs.json';require(sha(root/rel)==d['files'][rel],'Frozen job evidence differs');jobs=read(root/rel)
        rel='provenance/config.json' if scope=='single' else 'provenance/prepare_manifest.json'
        require(sha(root/rel)==d['files'][rel],'Frozen preparation config differs');cfg=read(root/rel)
        require(cfg['rdkit_version']==rdBase.rdkitVersion,'Use generation RDKit version on 66')
        brics,g=functions(cfg['scripts']);controls={j['id']:j for j in d['jobs'] if j['role']=='source'};sources={};cache={}
        for j in d['jobs']:
            if j['role']!='generated':continue
            identity=dict(scope=scope,product_id=j['id'],source_task_id=j['source_task_id'],job_id=j['job_id'],pocket=j['pocket'],sdf_sha256=d['files'][j['sdf']])
            try:
                proof=jobs[j['job_id']];e=proof['entry'];e=json.loads(e) if isinstance(e,str) else e
                require(proof['id']==j['job_id']==key([j['pocket'],e]) and proof['pocket']==j['pocket'] and proof['source_index']==j['source_index']==e['source_index'],'Frozen job binding differs')
                sid=j['source_task_id'];sjob=controls[sid]
                if sid not in sources:sources[sid]=load_mol(root/sjob['sdf'],d['files'][sjob['sdf']])
                src=sources[sid]
                if j['job_id'] not in cache:
                    aset=source_picks(src,e,cfg['criteria'],scope,brics)
                    cache[j['job_id']]=region_features(src,aset)
                prod=load_mol(root/j['sdf'],d['files'][j['sdf']]);inferred=product_check(prod,e,g)
                sf=cache[j['job_id']];pf=region_features(prod,set(range(e['k'])))
                row=dict(identity,region_status='ok',source_sdf_sha256=d['files'][sjob['sdf']],source_scored_smiles=Chem.MolToSmiles(src),product_scored_smiles=Chem.MolToSmiles(prod),n_free=e['n_free'],n_anchors=len(e['frags']),
                    min_similarity=min(b['path_tanimoto'] for b in e['building_blocks']),max_pose_rmsd=max(b['pose_rmsd'] for b in e['building_blocks']),readback_inferred_anchor_tags=inferred)
                for name in sf:row.update({'source_'+name:sf[name],'product_'+name:pf[name],'delta_'+name:pf[name]-sf[name]})
                records.append(row)
            except (MemoryError,OSError):raise
            except Exception as exc:errors.append(dict(identity,error=type(exc).__name__+': '+str(exc)));records.append(dict(identity,region_status='error'))
            if len(records)%1000==0:write(out/'progress.json',dict(status='running',processed=len(records),errors=len(errors)))
        require(sha(root/'dataset_manifest.json')==manifest_sha,'Input manifest changed')
        provenance[scope]=dict(dataset_manifest_sha256=manifest_sha,rdkit_version=rdBase.rdkitVersion)
    fields=sorted(set().union(*(r.keys() for r in records)))
    with (out/'regions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    write(out/'errors.json',errors)
    report=dict(status='complete' if not errors else 'complete_with_errors',n_products=len(records),n_errors=len(errors),inputs=provenance,regions_sha256=sha(out/'regions.csv'),script_sha256=sha(__file__),
        interpretation='Region features from exact SDF order and frozen job evidence. Stereo tag inference is reported, not asserted as full stereochemical fidelity.')
    write(out/'manifest.json',report);write(out/'progress.json',report);print(json.dumps({k:report[k] for k in ['status','n_products','n_errors']}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--single-dir',default='/nvme/zhaosh/runs/20261030_singleblock_energy');p.add_argument('--double-dir',default='/nvme/zhaosh/runs/20261005_multianchor_full93_energy')
    p.add_argument('--out-dir',default='/nvme/zhaosh/runs/filter_regions_20261104');export(p.parse_args())
