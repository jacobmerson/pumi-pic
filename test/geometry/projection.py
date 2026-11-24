#!/usr/bin/env python3
"""Master closest-point API tested against exact closed-subsimplex projection."""
import argparse,json,math,subprocess,tempfile
from fractions import Fraction as F
from pathlib import Path
from distance_fixtures import generate
from oracle import real,distance2

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('worker');p.add_argument('--dim',type=int,choices=[2,3],required=True);p.add_argument('--output',type=Path);a=p.parse_args()
 cases=generate(a.dim);rows=[f'PUMIPIC_BOUNDED_V1 {a.dim} {len(cases)}']
 for c in cases:
  vertices=c['vertices']+[c['vertices'][0]]*(3-len(c['vertices']))
  rows.append(' '.join(map(str,[c['dim'],c['expected'],*c['point'],*(x for v in vertices for x in v),c['tau']])))
 with tempfile.TemporaryDirectory(prefix='pumipic-geometry-') as tmp:
  file=Path(tmp)/'projection.dat';file.write_text('\n'.join(rows)+'\n')
  result=subprocess.run([a.worker,str(file)],text=True,capture_output=True,timeout=120)
 if result.returncode:raise RuntimeError(result.stdout+result.stderr)
 replies=[json.loads(line.split(' ',1)[1]) for line in result.stdout.splitlines() if line.startswith('PROJECTION_REPLY ')]
 assert len(replies)==len(cases)
 failures=[]
 for i,(c,r) in enumerate(zip(cases,replies)):
  assert r['case']==i
  q=[real(v) for v in r['point']];vs=[list(map(F.from_float,p)) for p in c['vertices']];x=list(map(F.from_float,c['point']));errors=[]
  if not all(math.isfinite(v) for v in q):errors=['nonfinite_projection']
  else:
   point=list(map(F.from_float,q));budget=F(64*max(math.ulp(v) for p in c['vertices']+[c['point']] for v in p))
   if distance2(vs,point)>budget**2:errors.append('projection_off_primitive')
   exact=distance2(vs,x);actual=sum((v-w)**2 for v,w in zip(point,x))
   root=F(math.nextafter(math.sqrt(float(exact)),math.inf))
   if actual>exact+2*budget*root+budget**2:errors.append('not_closest')
  if errors:failures.append(dict(case=i,entity_dim=c['dim'],errors=errors,input=c,reply=r))
 out=dict(dim=a.dim,cases=len(cases),failures=len(failures),results=failures,scope='public closest_point_on_triangle; vertex/edge inputs represented as collapsed triangles; stress cases remain explicit')
 if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2)+'\n')
 print('PROJECTION_SUMMARY '+json.dumps({k:v for k,v in out.items() if k!='results'}))
 return int(bool(failures))
if __name__=='__main__':raise SystemExit(main())
