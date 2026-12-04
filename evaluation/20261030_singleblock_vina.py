#!/usr/bin/env python
"""Read-only single-block export on 66; frozen paired Vina docking on 156."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import signal
import tarfile

V = importlib.import_module('20261005_multianchor_full_vina')
P, require, sha = V.P, V.require, V.sha
SELF = Path(__file__).resolve()
VERSION = 'singleblock-vina-20261030-v1'
SCRIPT_NAMES = (SELF.name, '20261030_singleblock_vina_start156.sh', '20261005_multianchor_full_vina.py', *V.HELPERS)


def script_hashes():
    return {n: sha(SELF.parent / n) for n in SCRIPT_NAMES}


def validate_dataset(root):
    root = Path(root).resolve()
    d = P.read_json(root / 'dataset_manifest.json')
    require(d['version'] == VERSION and d['status'] == 'complete', 'Incomplete/unknown dataset')
    require(d['script_hashes'] == script_hashes(), 'Export/run code changed')
    for name, digest in d['files'].items():
        require(sha(P.safe_path(root, name)) == digest, 'Payload changed: ' + name)
    jobs = d['jobs']; controls = {j['id']: j for j in jobs if j['role'] == 'source'}
    products = [j for j in jobs if j['role'] == 'generated']
    pockets = {p['pocket']: p for p in d['pockets']}
    require(len(jobs) == len({j['id'] for j in jobs}) == d['n_tasks'] and
            len(controls) == d['n_source'] > 0 and len(products) == d['n_generated'] > 0 and
            len(jobs) == len(controls) + len(products), 'Task count/role mismatch')
    require(len(pockets) == len(d['pockets']) == d['n_pockets'], 'Pocket count mismatch')
    require(len({(j['pocket'], j['smiles']) for j in products}) == len(products), 'Duplicate products')
    counts = Counter(j['pocket'] for j in products)
    require(all(counts[pid] == p['n_unique_valid'] for pid, p in pockets.items()), 'Pocket product counts differ')
    expected = {j['sdf'] for j in jobs}
    actual = {p.relative_to(root).as_posix() for folder in ('sources', 'generated')
              for p in (root / folder).rglob('*.sdf')}
    require(len(expected) == len(jobs) and expected == actual, 'Mixed/missing SDF files')
    for j in jobs:
        pid = j['pocket']; source = controls.get(j['source_task_id'])
        require(pid in pockets and P.re.fullmatch(r'[A-Za-z0-9_-]+', pid) and
                isinstance(j['mol_index'], int) and j['mol_index'] >= 0 and
                j['id'] == f"{pid}/{j['role']}/{j['mol_index']}" and
                j['sdf'] in d['files'] and j['pocket_path'] == f'pockets/{pid}.pdb' and
                j['pocket_path'] in d['files'], 'Unsafe/unhashed task')
        require(source and source['pocket'] == pid and source['source_index'] == j['source_index'] and
                source['mol_index'] == source['source_index'] and source['source_task_id'] == source['id'],
                'Product/control identity mismatch')
        if j['role'] == 'generated':
            require(j['single_anchor_connected'] is True and j['no_severe_clash'] is True,
                    'Unexpected single-block product selection')
    require({j['source_task_id'] for j in products} == set(controls), 'Unreferenced controls')
    return d


_frozen_report = V.report


def report(out, data, rows, state):
    result = _frozen_report(out, data, rows, state)
    result['interpretation'] = ('Redocked Vina: product minus its own frozen source, lower is better. '
        'All unique connected single-block products without severe pocket clashes; no additional filter. '
        'Failed scores are missing, never zero; failures count as unsuccessful in all-product fractions. '
        'All 93 benchmark pockets (or the explicitly validated fixture scope), raw failures and positive scores retained. '
        'Redocking does not evaluate the fixed generated pose or establish experimental affinity or a synthetic route.')
    P.write_json(out / 'summary.json', result)
    return result


# Only this imported module instance is adapted. Original files/protocols stay frozen.
V.VERSION = VERSION
V.validate_dataset = validate_dataset
V.report = report


def export(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'
    S = importlib.import_module('20261030_singleblock')
    F = S.F
    work, dest = Path(args.work_dir).resolve(), Path(args.out_dir).resolve()
    archive = Path(str(dest) + '.tar.gz')
    require(dest != work and not dest.is_relative_to(work), 'Use a separate export directory')
    require(not dest.exists() and not archive.exists(), 'Export destination exists; use a new directory')
    require(not (work / '.single.lock').exists(), 'Generation lock exists; do not export a live run')
    names = ('config.json', 'prepared.json', 'runtime.json', 'status.json', 'report.json')
    before = {n: sha(work / n) for n in (*names, 'jobs.sqlite', 'results.sqlite')}
    database_state = {n: V.file_state(work/n) for n in ('jobs.sqlite','results.sqlite')}
    docs = {n: P.read_json(work / n) for n in names}
    plan, prep, runtime, generation = [docs[n] for n in ('config.json', 'prepared.json', 'runtime.json', 'report.json')]
    require(plan['version'] == runtime['version'] == generation['version'] == S.VERSION, 'Generation version mismatch')
    require(docs['status.json']['status'] == generation['status']['status'] == 'complete' and
            prep['status'] == 'complete' and prep['mcs_timeout_unresolved'] == 0, 'Generation/preparation incomplete')
    require(before['jobs.sqlite'] == prep['jobs_sha256'] and before['config.json'] == prep['config_sha256'] and
            before['prepared.json'] == runtime['prepared_sha'], 'Prepared input drift')
    require(plan['scripts'] == runtime['scripts'] == S.hashes(), 'Frozen generation code changed')
    require(runtime['samples_per_job'] == 20 and runtime['batch_size'] == 10 and
            runtime['clash_scale'] == plan['criteria']['clash_scale'], 'Sampling protocol drift')
    require(len(plan['pockets']) == generation['n_pockets'] == args.expect_pockets and
            generation['n_unique'] == args.expect_generated, 'Unexpected pocket/product count')
    C = S.single_context(F.chemistry())
    require(C.rdkit.__version__ == plan['rdkit_version'], 'Export must use generation RDKit version')
    dest.mkdir(parents=True)
    files, source_jobs, product_jobs, proof = {}, {}, [], {}

    def put(name, content):
        path = P.safe_path(dest, name); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode('utf-8') if isinstance(content, str) else content)
        files[name] = sha(path)

    counts = Counter(); raw_counts = Counter(); job_counts = Counter(); accepted = Counter(); classes = {}
    with closing(V.read_db(work / 'jobs.sqlite')) as jobs, closing(V.read_db(work / 'results.sqlite')) as results:
        alljobs = {j['id']: dict(j) for j in jobs.execute('SELECT * FROM jobs')}
        require(len(alljobs) == generation['n_jobs'], 'Job count mismatch')
        require(dict(jobs.execute('SELECT status,count(*) FROM sources GROUP BY status')) == generation['source_counts'], 'Source selection counts differ')
        require(jobs.execute('SELECT count(*) FROM sources').fetchone()[0] == plan['expected_source_records'], 'Source denominator mismatch')
        for jid, job in alljobs.items():
            e = json.loads(job['entry']); pid = job['pocket']; job_counts[pid] += 1
            require(jid == F.key([pid, e]) and pid in plan['pockets'] and e['source_index'] == job['source_index'], 'Frozen job identity changed')
            require(jobs.execute('SELECT status FROM sources WHERE pocket=? AND source_index=?', (pid, job['source_index'])).fetchone()[0] == 'selected', 'Job source not selected')
            for batch in (0, 1):
                uid = F.key([jid, 1, batch, runtime['seed']])
                unit = results.execute('SELECT * FROM units WHERE id=?', (uid,)).fetchone()
                require(unit is not None and unit['state'] == 'complete' and unit['raw'] is not None and
                        unit['job_id'] == jid and unit['pocket'] == pid and unit['pass'] == 1 and unit['batch'] == batch and
                        unit['n_requested'] == 10 and unit['seed'] == int(uid[:8], 16) % 2147483647,
                        'Incomplete/misbound raw unit')
                require(hashlib.sha256(unit['raw']).hexdigest() == unit['raw_sha256'], 'Raw checksum mismatch')
                samples = results.execute('SELECT * FROM samples WHERE unit_id=? ORDER BY sample_index', (uid,)).fetchall()
                require([s['sample_index'] for s in samples] == list(range(10)) and all(s['pocket'] == pid for s in samples), 'Missing/misbound classifications')
                raw_counts[pid] += 10
        require(results.execute('SELECT count(*) FROM units').fetchone()[0] == len(alljobs)*2 and
                results.execute('SELECT count(*) FROM samples').fetchone()[0] == len(alljobs)*20, 'Extra units/samples')
        unique_accepted = results.execute("SELECT count(*) FROM (SELECT pocket,smiles FROM samples WHERE graph_status='accepted' AND no_clash=1 GROUP BY pocket,smiles)").fetchone()[0]
        require(unique_accepted == args.expect_generated == results.execute('SELECT count(*) FROM products').fetchone()[0], 'Accepted/product count mismatch')
        geom = {}; last_uid = None
        for prod in results.execute('SELECT * FROM products ORDER BY pocket,unit_id,sample_index'):
            pid = prod['pocket']; job = alljobs[prod['job_id']]; e = json.loads(job['entry'])
            require(pid == job['pocket'] and prod['source_index'] == job['source_index'], 'Product source binding changed')
            unit = results.execute('SELECT * FROM units WHERE id=?', (prod['unit_id'],)).fetchone()
            sample = results.execute('SELECT * FROM samples WHERE unit_id=? AND sample_index=?', (prod['unit_id'], prod['sample_index'])).fetchone()
            require(unit['job_id'] == job['id'] and sample is not None and sample['graph_status'] == 'accepted' and sample['no_clash'] == 1 and
                    sample['pocket'] == pid and sample['smiles'] == prod['smiles'] and sample['molblock'] == prod['molblock'], 'Product/classification mismatch')
            if last_uid != unit['id']:
                with C.np.load(io.BytesIO(unit['raw']), allow_pickle=False) as raw:
                    xyz, nums = raw['xyz_real'], raw['atomic_numbers']
                last_uid = unit['id']
            require(xyz.shape == (10, e['k']+e['n_free'], 3) and nums.shape == xyz.shape[:2], 'Raw shape mismatch')
            i = prod['sample_index']; mol = C.G.reconstruct(xyz[i], nums[i], e)
            require(C.V.judge_bridge(mol, e)['single_anchor_connected'], 'Single anchor check failed')
            if pid not in geom:
                pdb = Path(plan['pockets'][pid]['pdb_path'])
                require(sha(pdb) == plan['input_hashes'][str(pdb)], 'Pocket input drift')
                geom[pid] = C.V.pocket_arrays(pdb)
            require(C.V.pocket_geometry(mol, geom[pid], runtime['clash_scale'])['clash_atoms'] == 0, 'Product clash check failed')
            require(C.Chem.MolToSmiles(mol, isomericSmiles=True) == prod['smiles'] and C.Chem.MolToMolBlock(mol) == prod['molblock'], 'Raw replay differs from generated product')
            # Preserve the original SDF bytes/coordinates. Do not reinterpret the
            # dedup identity using MolBlock readback (it can infer unspecified stereo).
            idx = counts[pid]; counts[pid] += 1
            sid = f"{pid}/source/{prod['source_index']}"
            common = dict(pocket=pid, pocket_path=f'pockets/{pid}.pdb', source_index=prod['source_index'], source_task_id=sid)
            if sid not in source_jobs:
                src = Path(e['source_snapshot'])
                require(sha(src) == prep['snapshots'][str(src)] and C.V.md5(src) == e['source_md5'], 'Frozen source snapshot drift')
                rel = f"sources/{pid}/{prod['source_index']}.sdf"; put(rel, src.read_bytes())
                require(files[rel] == prep['snapshots'][str(src)], 'Source changed while copying')
                source_jobs[sid] = dict(common, id=sid, role='source', mol_index=prod['source_index'], sdf=rel)
            else:
                require(sha(e['source_snapshot']) == files[source_jobs[sid]['sdf']], 'Inconsistent source snapshots')
            rel = f'generated/{pid}/{idx}.sdf'; put(rel, prod['molblock']+'\n$$$$\n')
            product_jobs.append(dict(common, id=f'{pid}/generated/{idx}', role='generated', mol_index=idx, sdf=rel,
                smiles=prod['smiles'], job_id=job['id'], unit_id=prod['unit_id'], sample_index=i,
                raw_sha256=unit['raw_sha256'], single_anchor_connected=True, no_severe_clash=True))
            proof[job['id']] = dict(job, entry=e)
            if len(product_jobs) % 500 == 0:
                print(f"Verified products: {len(product_jobs)}/{args.expect_generated}", flush=True)
        for pid in plan['pockets']:
            classes[pid] = dict(results.execute('SELECT graph_status,count(*) FROM samples WHERE pocket=? GROUP BY graph_status', (pid,)))
            accepted[pid] = classes[pid].get('accepted', 0)
    require(sum(raw_counts.values()) == generation['n_raw'], 'Raw denominator mismatch')
    rows = []
    require({r['pocket'] for r in generation['pockets']} == set(plan['pockets']) and len(generation['pockets']) == args.expect_pockets, 'Report scope mismatch')
    for p in generation['pockets']:
        pid = p['pocket']
        require((p['n_jobs'], p['n_raw'], p['n_unique'], p['n_accepted'], p['status_counts']) ==
                (job_counts[pid], raw_counts[pid], counts[pid], accepted[pid], classes[pid]), 'Generation report differs from database')
        pdb = Path(plan['pockets'][pid]['pdb_path']); put(f'pockets/{pid}.pdb', pdb.read_bytes())
        require(files[f'pockets/{pid}.pdb'] == plan['input_hashes'][str(pdb)], 'Frozen pocket changed')
        rows.append(dict(pocket=pid, status='complete', n_raw_received=p['n_raw'], n_unique_valid=p['n_unique']))
    require(len(product_jobs) == args.expect_generated and sum(counts[p] > 0 for p in counts) == generation['n_pockets_with_products'], 'Product coverage mismatch')
    for name in names:
        put('provenance/'+name, (work/name).read_bytes())
        require(files['provenance/'+name] == before[name], 'Provenance changed while exporting')
    require(all(sha(work/n) == digest for n, digest in before.items()), 'Generation files changed during export')
    require(not (work/'.single.lock').exists() and all(V.file_state(work/n) == state for n,state in database_state.items()), 'Database/WAL changed during export')
    put('provenance/used_jobs.json', json.dumps(proof, ensure_ascii=False))
    d = dict(version=VERSION, status='complete', script_hashes=script_hashes(), files=files,
        generation_work_dir=str(work), generation_input_hashes=before, generation_report=generation,
        n_pockets=len(rows), n_generated=len(product_jobs), n_source=len(source_jobs),
        n_tasks=len(product_jobs)+len(source_jobs), pockets=rows,
        jobs=sorted(source_jobs.values(), key=lambda j:j['id'])+product_jobs,
        selection='All unique accepted single-block products; source control bound by (pocket, source_index).')
    P.write_json(dest/'dataset_manifest.json', d)
    validate_dataset(dest)
    with tarfile.open(str(archive)+'.tmp', 'w:gz') as tar:
        tar.add(dest, arcname=dest.name)
        for name in SCRIPT_NAMES: tar.add(SELF.parent/name, arcname='scripts/'+name)
    Path(str(archive)+'.tmp').replace(archive)
    Path(str(archive)+'.sha256').write_text(sha(archive)+'  '+archive.name+'\n', encoding='ascii')
    print(json.dumps(dict(status='export_complete', products=len(product_jobs), sources=len(source_jobs), pockets=len(rows), archive=str(archive)), ensure_ascii=False))


def status(args):
    out = Path(args.dataset_dir)/'vina_redock'
    for name, keys in [('progress.json', ('status','completed','total','n_failed','pid')),
                       ('summary.json', ('n_paired','n_failed','n_pending','median_paired_delta','fraction_not_worse_paired'))]:
        path = out/name
        if path.exists():
            d = P.read_json(path); print(name+': '+json.dumps({k:d[k] for k in keys if k in d}))
            if name == 'progress.json' and d.get('pid'):
                try: os.kill(int(d['pid']), 0); live = True
                except OSError: live = False
                print('Recorded PID exists:', live)
        else: print(name+': not written yet')


def main():
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='action', required=True)
    a = sub.add_parser('export'); a.add_argument('--work-dir', required=True); a.add_argument('--out-dir', required=True)
    a.add_argument('--expect-pockets', type=int, default=93); a.add_argument('--expect-generated', type=int, default=7959)
    a.set_defaults(func=export)
    a = sub.add_parser('dock'); a.add_argument('--dataset-dir', required=True)
    a.add_argument('--vina-exe', default='~/vina/vina_1.2.7_linux_x86_64'); a.add_argument('--obabel-exe', default='obabel')
    a.add_argument('--cpu', type=int, default=10)
    for name, value in [('dock-timeout',600.), ('conversion-timeout',600.), ('report-interval',60.)]: a.add_argument('--'+name, type=float, default=value)
    a.add_argument('--resume', action='store_true'); a.add_argument('--retry-failed', action='store_true'); a.set_defaults(func=V.dock)
    a = sub.add_parser('status'); a.add_argument('--dataset-dir', required=True); a.set_defaults(func=status)
    a = sub.add_parser('verify'); a.add_argument('--dataset-dir', required=True); a.set_defaults(func=lambda x: print('Dataset verified:', validate_dataset(x.dataset_dir)['n_tasks'], 'tasks'))
    args = parser.parse_args()
    if os.name == 'posix': signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')))
    if args.action == 'dock': require(not args.retry_failed or args.resume, '--retry-failed requires --resume')
    args.func(args)


if __name__ == '__main__': main()
