"""Retrospective feature-only filtering audit; scores are outcomes, never rules."""
import argparse,csv,hashlib,json,operator
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem,rdBase
from rdkit.Chem import Descriptors,rdMolDescriptors as D
ROOT=Path(__file__).resolve().parents[1]
METRICS=['sa_norm','brsa_norm','rascore','route_found']
FOLDERS={'sa_norm':'paired_sa_v2_20261102','brsa_norm':'paired_brsa_20261102','rascore':'paired_ra_20261102'}
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return pd.read_csv(p,keep_default_na=False)
def jsonout(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def features(s):
    m=Chem.MolFromSmiles(s);require(m is not None,'Invalid scored SMILES')
    return dict(heavy_atoms=m.GetNumHeavyAtoms(),aromatic_rings=D.CalcNumAromaticRings(m),rings=D.CalcNumRings(m),
        stereo_centres=len(Chem.FindMolChiralCenters(m,includeUnassigned=True)),rotatable=D.CalcNumRotatableBonds(m),
        spiro=D.CalcNumSpiroAtoms(m),bridgeheads=D.CalcNumBridgeheadAtoms(m),max_ring_size=max(map(len,m.GetRingInfo().AtomRings()),default=0),
        mw=Descriptors.MolWt(m),aromatic_atoms=sum(a.GetIsAromatic() for a in m.GetAtoms()))

def rulebook():
    rules=[]
    def add(id,label,phase,*conditions):rules.append(dict(id=id,label=label,phase=phase,conditions=list(conditions)))
    add('all','全部产物基线','baseline')
    add('stereo0','潜在手性中心不增加','post',('delta_stereo_centres','le',0))
    add('stereo1','潜在手性中心最多增加1','post',('delta_stereo_centres','le',1))
    add('aromatic','芳香环数不减少','post',('delta_aromatic_rings','ge',0))
    add('aromatic_atoms','芳香原子数不减少','post',('delta_aromatic_atoms','ge',0))
    add('size0','重原子数不增加','candidate_budget',('delta_heavy_atoms','le',0))
    add('size2','重原子数最多增加2','candidate_budget',('delta_heavy_atoms','le',2))
    add('rings0','总环数不增加','post',('delta_rings','le',0))
    add('ring7','最大感知环不超过7元','post',('product_max_ring_size','le',7))
    add('spiro0','螺原子数不增加','post',('delta_spiro','le',0))
    add('bridge0','桥头原子数不增加','post',('delta_bridgeheads','le',0))
    add('rotatable2','可旋转键最多增加2','post',('delta_rotatable','le',2))
    add('simple_combo','芳香环不减且潜在手性中心不增','post',('delta_aromatic_rings','ge',0),('delta_stereo_centres','le',0))
    add('mild_combo','芳香环不减、手性中心最多+1、重原子最多+2','post',('delta_aromatic_rings','ge',0),('delta_stereo_centres','le',1),('delta_heavy_atoms','le',2))
    add('free_stereo0','自由区潜在手性中心不增加','region_post',('delta_free_stereo','le',0))
    add('free_aromatic','自由区芳香原子不减少','region_post',('delta_free_aromatic_atoms','ge',0))
    add('anchor_aromatic','锚内芳香原子不减少','region_candidate',('delta_anchor_aromatic_atoms','ge',0))
    add('junction_stereo0','接头自由端手性中心不增加','region_post',('delta_junction_free_stereo','le',0))
    add('junction_degree3','接头自由端重原子邻居不超过3','region_post',('product_junction_max_free_degree','le',3))
    add('free_degree4','自由区不含四重原子邻接碳','region_post',('product_free_degree4_carbons','le',0))
    add('free_oo_nn','自由区不含O–O/N–N键（探索性）','region_post',('product_free_oo_nn_bonds','le',0))
    add('free_ring7','自由区内部最大感知环不超过7元','region_post',('product_free_max_ring_size','le',7))
    add('budget8','自由重原子预算不超过8','region_candidate',('n_free','le',8))
    add('budget12','自由重原子预算不超过12','region_candidate',('n_free','le',12))
    add('similarity07','每块Path-Tanimoto至少0.7','region_candidate',('min_similarity','ge',0.7))
    add('similarity08','每块Path-Tanimoto至少0.8','region_candidate',('min_similarity','ge',0.8))
    add('rmsd1','每块放置RMSD不超过1Å','region_candidate',('max_pose_rmsd','le',1.0))
    add('free_combo','自由区芳香原子不减且手性中心不增','region_post',('delta_free_aromatic_atoms','ge',0),('delta_free_stereo','le',0))
    return rules

def mask_for(df,rule):
    known=pd.Series(True,index=df.index);keep=known.copy()
    for field,op,value in rule['conditions']:
        require(not any(x in field for x in METRICS),'Outcome leakage into filtering rule')
        if field not in df:known[:]=False;keep[:]=False;continue
        v=pd.to_numeric(df[field],errors='coerce');known&=v.notna();keep&=getattr(operator,op)(v,value)
    if rule['phase'].startswith('region'):
        known&=df.get('region_status',pd.Series('missing',index=df.index)).eq('ok')
    return keep&known,known

def load(base):
    frames=[];mols={};input_hashes={}
    def get(p):input_hashes[str(p)]=sha(p);return read(p)
    for scope,n,ns in [('single',7959,290),('double',13593,294)]:
        frame=None
        for metric,folder in FOLDERS.items():
            ps=get(base/folder/(scope+'_pairs.csv'));ms=get(base/folder/(scope+'_molecules.csv'))
            require(len(ps)==n and len(ms)==n+ns and not ps.product_id.duplicated().any() and not ms.id.duplicated().any(),'Incomplete/duplicate cohort')
            require(ps.pair_status.eq('ok').all() and ms.status.eq('ok').all(),'Unexpected missing scores')
            if frame is None:frame=ps[['scope','pocket','product_id','source_task_id','source_index','job_id']].copy()
            else:require(frame[['product_id','source_task_id','source_index']].set_index('product_id').sort_index().equals(ps[['product_id','source_task_id','source_index']].set_index('product_id').sort_index()),'Source binding differs')
            cols=['product_id','source_'+metric,'product_'+metric,'delta_'+metric]
            frame=frame.merge(ps[cols],on='product_id',validate='one_to_one')
            require(np.allclose(frame['product_'+metric]-frame['source_'+metric],frame['delta_'+metric],atol=1e-12,rtol=0),'Score delta differs')
            for r in ms.to_dict('records'):
                k=(scope,r['id'])
                if k in mols:require(all(r[c]==mols[k][c] for c in ['sdf_sha256','scored_smiles','source_task_id']),'Molecular provenance differs')
                else:mols[k]=r
        frames.append(frame)
    df=pd.concat(frames,ignore_index=True)
    aiz=get(base/'aizynth/paired_molecules.csv');ma=get(base/'aizynth/molecule_scores.csv')
    require(len(aiz)==len(df) and len(ma)==22136 and not aiz[['scope','product_id']].duplicated().any(),'AiZ count/identity differs')
    for r in ma.to_dict('records'):
        require(r['status']=='ok' and hashlib.sha256(mols[(r['scope'],r['id'])]['scored_smiles'].encode()).hexdigest()==r['target_key'],'AiZ structure hash mismatch')
    require(not ma[['scope','id']].duplicated().any(),'Duplicate AiZ molecular identity')
    require(aiz.pair_status.eq('ok').all() and aiz.source_route_found.isin([0,1]).all() and aiz.product_route_found.isin([0,1]).all(),'Invalid route results')
    require((aiz.product_route_found-aiz.source_route_found).eq(aiz.delta_route_found).all(),'Route delta differs')
    aiz=aiz.rename(columns={'source_task_id':'aiz_source_id'})
    df=df.merge(aiz[['scope','product_id','aiz_source_id','source_route_found','product_route_found','delta_route_found']],on=['scope','product_id'],validate='one_to_one')
    require(df.source_task_id.eq(df.aiz_source_id).all(),'AiZ source mismatch');df=df.drop(columns='aiz_source_id')
    cache={};extra=[]
    for r in df.to_dict('records'):
        z={}
        for role,identity in [('source',r['source_task_id']),('product',r['product_id'])]:
            m=mols[(r['scope'],identity)];s=m['scored_smiles']
            if s not in cache:cache[s]=features(s)
            z[role+'_scored_smiles']=s;z[role+'_sdf_sha256']=m['sdf_sha256']
            for name,v in cache[s].items():z[role+'_'+name]=v
        for name in cache[s]:z['delta_'+name]=z['product_'+name]-z['source_'+name]
        extra.append(z)
    return pd.concat([df,pd.DataFrame(extra)],axis=1),input_hashes

def analyze(a):
    base=Path(a.input_dir);out=Path(a.out_dir);require(not out.exists(),'Output exists; choose another directory');out.mkdir(parents=True)
    df,hashes=load(base);rules=rulebook();jsonout(out/'rules.json',rules)
    region_metadata=None
    if a.regions:
        p=Path(a.regions);region_metadata=json.loads(p.with_name('manifest.json').read_text(encoding='utf-8-sig'))
        require(sha(p)==region_metadata['regions_sha256'],'Region CSV checksum differs');rr=read(p)
        require(len(rr)==len(df) and not rr[['scope','product_id']].duplicated().any(),'Region count/duplicates')
        merged=df.merge(rr,on=['scope','product_id'],suffixes=('','_region'),validate='one_to_one')
        require(len(merged)==len(df) and merged.source_task_id.eq(merged.source_task_id_region).all() and merged.job_id.eq(merged.job_id_region).all() and merged.product_sdf_sha256.eq(merged.sdf_sha256).all(),'Region binding differs')
        ok=merged.region_status.eq('ok')
        require(merged.loc[ok,'source_sdf_sha256'].eq(merged.loc[ok,'source_sdf_sha256_region']).all(),'Region source hash differs')
        df=merged;hashes[str(p)]=sha(p)
    summary=[];coverage=[];flags=df[['scope','pocket','product_id','source_task_id','job_id']].copy()
    for rule in rules:
        keep,known=mask_for(df,rule);flags[rule['id']]=np.where(~known,'unknown',np.where(keep,'pass','reject'))
        for scope,g in df.groupby('scope'):
            h=g.loc[keep.loc[g.index]];original_counts=g.groupby('pocket').size();selected_counts=h.groupby('pocket').size()
            # Cohorts retain zero-output pockets via the frozen full score reports.
            allp=read(base/FOLDERS['sa_norm']/(scope+'_pockets.csv')).pocket.tolist()
            require(len(allp)==len(set(allp))==93,'Expected all 93 pockets')
            row=dict(scope=scope,rule=rule['id'],label=rule['label'],n_all=len(g),n_evaluable=int(known.loc[g.index].sum()),n_unknown=int((~known.loc[g.index]).sum()),n_kept=len(h),retained_fraction=len(h)/len(g),
                n_sources=h.source_task_id.nunique(),n_pockets=h.pocket.nunique(),coverage_fraction_93=h.pocket.nunique()/93,n_pockets_at_least20=int((selected_counts>=20).sum()),n_pockets_at_least100=int((selected_counts>=100).sum()))
            for metric in METRICS:
                delta=h['delta_'+metric]
                row[metric+'_mean_delta']=float(delta.mean()) if len(h) else None
                row[metric+'_median_delta']=float(delta.median()) if len(h) else None
                row[metric+'_fraction_improved']=float((delta>0).mean()) if len(h) else None
                row[metric+'_source_equal_delta']=float(h.groupby('source_task_id')['delta_'+metric].mean().mean()) if len(h) else None
                row[metric+'_pocket_equal_delta']=float(h.groupby('pocket')['delta_'+metric].mean().mean()) if len(h) else None
                row[metric+'_discarded_mean_delta']=float(g.loc[~keep.loc[g.index],'delta_'+metric].mean()) if len(h)<len(g) else None
            summary.append(row)
            for pid in allp:coverage.append(dict(scope=scope,rule=rule['id'],pocket=pid,n_original=int(original_counts.get(pid,0)),n_kept=int(selected_counts.get(pid,0))))
    for name,table in [('paired_features',df),('filter_flags',flags),('filter_summary',pd.DataFrame(summary)),('pocket_coverage',pd.DataFrame(coverage))]:table.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig')
    jsonout(out/'audit.json',dict(status='complete',n_products=len(df),rdkit_version=rdBase.rdkitVersion,inputs=hashes,script_sha256=sha(__file__),rule_sha256=sha(out/'rules.json'),region_metadata=region_metadata,
        interpretation='Exploratory retrospective feature filters. No outcome enters decisions. Thresholds are not held-out validated; no causality or route guarantee. Unknown region evidence never counts as pass. Source/pocket-equal deltas are conditional on retained units.'))
    print(json.dumps(dict(status='complete',n_products=len(df),n_rules=len(rules),regions_loaded=bool(a.regions),out_dir=str(out)),ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-dir',default=str(ROOT/'outputs/20261104_synthesis_diagnosis'));p.add_argument('--out-dir',default=str(ROOT/'outputs/20261104_filter_audit'));p.add_argument('--regions');analyze(p.parse_args())
