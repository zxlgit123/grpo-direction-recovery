"""Run the five fixed-design modules and validate raw outputs."""
from pathlib import Path
import sys, subprocess, csv, platform, json, hashlib
import numpy as np
import scipy, matplotlib
if not __debug__:
    raise RuntimeError("Enable assertions.")
base=Path(__file__).resolve().parent
out=base/'results'
for script in ['e1','e2a','e2b','e2c','e3']:
    subprocess.run([sys.executable,str(base/(script+'.py'))],check=True)
def read(name):
    with (out/(name+'.csv')).open(encoding='utf-8') as f:
        yield from csv.DictReader(f)
assert sum(1 for row in read('e1_grid'))==287712
assert len(list(read('e2a')))==805
assert len(list(read('e2b_raw')))==39600
sample_rows = (row for row in read('e2b_raw') if row['mode']=='sample' and row['method']=='mean')
for i,(raw,direct) in enumerate(zip(sample_rows,read('e2b_direct'),strict=True)):
    assert all(raw[k]==direct[k] for k in ('case','index','budget','rep','truth'))
    both = int(raw['pos'])>0 and int(raw['neg'])>0
    assert int(direct['abstain'])==int(not both)
    assert direct['direction']==(raw['truth'] if both else '')
assert i==12799
for row in read('e2c_fit'):
    assert float(row['error'])<=1e-10+float(row['bound'])
J=np.load(out/'e3_raw.npz')['J']
assert J.shape==(6,3,100,3,4,129)
for i,r in enumerate(read('e3_summary')):
    scene,g,a,m=np.unravel_index(i,(6,3,3,4))
    v=J[scene,g,:,a,m,-1]-J[scene,g,:,a,0,-1]
    assert abs(v.mean()-float(r['vs_PG_mean']))<1e-12
    assert abs(v.std(ddof=1)/10-float(r['vs_PG_se']))<1e-12
assert i==215
manifest=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
              matplotlib=matplotlib.__version__,platform=platform.platform(),
              hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in
                      sorted(list(base.glob('*.py'))+list(out.glob('*.csv'))+[out/'e3_raw.npz'])})
(out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
print('PASS: E1 through E3, paired differences checked')
