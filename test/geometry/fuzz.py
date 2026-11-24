#!/usr/bin/env python3
"""Hypothesis discovery/shrinking through the same public-API worker as CTest."""
import argparse,hashlib,json,math
from fractions import Fraction as F
from itertools import permutations,product
from pathlib import Path
from driver import Worker


def strategy():
 from hypothesis import assume,strategies as st
 @st.composite
 def cases(draw):
  dim=draw(st.sampled_from([2,3]));scale=draw(st.integers(-8,8));thin=draw(st.sampled_from([0,-4,-12,-20,-32,-40]))
  shear=draw(st.sampled_from([-.5,0.,.5,1.]));offset=draw(st.lists(st.integers(-4,4),min_size=dim,max_size=dim))
  axes=draw(st.permutations(tuple(range(dim))))
  corners=list(product([0.,1.],repeat=dim));lookup={p:i for i,p in enumerate(corners)};cells=[]
  for order in permutations(range(dim)):
   point=[0.]*dim;cell=[lookup[tuple(point)]]
   for d in order:point[d]=1.;cell.append(lookup[tuple(point)])
   if sum(order[i]>order[j] for i in range(dim) for j in range(i+1,dim))%2:cell[-1],cell[-2]=cell[-2],cell[-1]
   cells.append(cell)
  def transform(p):
   q=list(p);q[-1]=math.ldexp(q[-1],thin);q[0]+=shear*q[-1]
   return [math.ldexp(q[axes[d]]+offset[d],scale) for d in range(dim)]
  vertices=list(map(transform,corners))
  def determinant(a):
   if len(a)==1:return a[0][0]
   return sum((-1)**c*a[0][c]*determinant([row[:c]+row[c+1:] for row in a[1:]]) for c in range(len(a)))
  for ids in cells:
   a=vertices[ids[0]];matrix=[[F(vertices[ids[c+1]][r])-F(a[r]) for c in range(dim)] for r in range(dim)]
   if determinant(matrix)<0:ids[-1],ids[-2]=ids[-2],ids[-1]
  cell=draw(st.sampled_from(cells))
  cuts=sorted(draw(st.lists(st.integers(1,15),min_size=dim,max_size=dim,unique=True)))
  positions=[0,*cuts,16];weights=[(b-a)/16 for a,b in zip(positions,positions[1:])]
  origin=[sum(w*vertices[v][d] for w,v in zip(weights,cell)) for d in range(dim)]
  start=draw(st.sampled_from(['interior','vertex','near_vertex','facet']))
  if start=='vertex':origin=vertices[cell[0]][:]
  elif start=='near_vertex':origin=[a+2.**-24*(b-a) for a,b in zip(vertices[cell[0]],origin)]
  elif start=='facet':origin=[sum(vertices[v][d] for v in cell[:dim])/dim for d in range(dim)]
  destination=draw(st.sampled_from(['inside','outside','short','stationary']))
  q=[draw(st.integers(0,16))/16 for _ in range(dim)]
  if destination=='outside':q[draw(st.integers(0,dim-1))]=draw(st.sampled_from([-.5,1.5]))
  target=transform(q)
  if destination=='short':target=[a+2.**-24*(b-a) for a,b in zip(origin,target)]
  if destination=='stationary':target=origin[:]
  return dict(id='fuzz',family='fuzz-'+start+'-'+destination,mesh=dict(kind='explicit',dim=dim,vertices=vertices,cells=cells),origin=origin,target=target,physical_tolerance=2.**(scale-45),source='Hypothesis affine conformal mesh; exact oracle')
 return cases()

class Failure(AssertionError):
 def __init__(self,case,errors,reply,reference):
  super().__init__(','.join(errors));self.case=case;self.errors=errors;self.reply=reply;self.reference=reference

def main():
 from hypothesis import given,settings,seed,HealthCheck,Phase,assume
 from hypothesis.database import DirectoryBasedExampleDatabase
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('worker');p.add_argument('--backend',default='csr',choices=['csr','scs','dps']);p.add_argument('--output',type=Path,required=True);p.add_argument('--examples',type=int,default=300);p.add_argument('--seed',type=int,default=1717);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=True);worker=Worker(a.worker,a.backend,timeout=20);evaluations=0
 @seed(a.seed)
 @settings(max_examples=a.examples,deadline=None,database=DirectoryBasedExampleDatabase(str(a.output/'database')),phases=[Phase.generate,Phase.shrink],suppress_health_check=[HealthCheck.too_slow,HealthCheck.filter_too_much])
 @given(strategy())
 def campaign(case):
  nonlocal evaluations
  try:errors,reply,reference=worker.evaluate(case)
  except ValueError:assume(False)
  except Exception as error:errors=['native_failure'];reply=dict(error=str(error));reference=None
  evaluations+=1
  if errors:raise Failure(case,errors,reply,reference)
 try:
  try:campaign()
  except Failure as failure:
   digest=hashlib.sha256(json.dumps(failure.case,sort_keys=True).encode()).hexdigest()[:16]
   failure.case['id']='fuzz-'+digest
   path=a.output/(digest+'.json')
   path.write_text(json.dumps(dict(version=1,cases=[failure.case],observed=dict(errors=failure.errors,reply=failure.reply,reference=failure.reference),seed=a.seed,evaluations=evaluations),indent=2)+'\n')
   print('FUZZ_FAILURE',path,','.join(failure.errors),flush=True);return 1
  print('FUZZ_PASS',json.dumps(dict(seed=a.seed,evaluations=evaluations)),flush=True);return 0
 finally:worker.close()
if __name__=='__main__':raise SystemExit(main())
