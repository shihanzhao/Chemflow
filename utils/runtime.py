"""Restore original relative paths without editing any server-source bytes.

The classified source files remain the editable source of truth. A hash-checked
runtime copy preserves dynamic imports and frozen dependency path/hash keys.
No data, model inference or remote connection is performed during preparation.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def safe(root, rel):
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise RuntimeError('Path outside repository/runtime: '+rel)
    return p

def prepare():
    manifest_path = ROOT/'configs/source_map.json'
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    cache = ROOT/'.runtime'/hashlib.sha256(raw).hexdigest()
    for item in manifest['files']:
        source = safe(ROOT, item['path'])
        if sha(source) != item['sha256']:
            raise RuntimeError('Source changed since packaging: '+item['path']+
                               '. Review and update the source map before running.')
        dest = safe(cache, item['source'])
        if dest.exists() and sha(dest) != item['sha256']:
            raise RuntimeError('Runtime copy changed: '+str(dest))
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name+'.'+str(os.getpid())+'.tmp')
            shutil.copyfile(source, tmp)
            tmp.replace(dest)
    return cache

def execute(source, args, module=None):
    cache = prepare()
    original = cache/'CovaGen-main'
    env = os.environ.copy()
    paths = [str(original/'CovaGen_uncond_cond/training'), str(original/'tools')]
    if env.get('PYTHONPATH'):
        paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(paths)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    command = [sys.executable, '-B']
    command += ['-m', module] if module else [str(safe(cache, source))]
    result = subprocess.run(command+list(args), env=env)
    raise SystemExit(result.returncode)

def dispatch(targets, description):
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('task', choices=sorted(targets))
    parser.add_argument('arguments', nargs=argparse.REMAINDER,
                        help='Arguments forwarded unchanged; use TASK --help.')
    args = parser.parse_args()
    forwarded = args.arguments
    if forwarded[:1] == ['--']:
        forwarded = forwarded[1:]
    source, module = targets[args.task]
    execute(source, forwarded, module)

if __name__ == '__main__':
    print(prepare())
