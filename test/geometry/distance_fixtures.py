#!/usr/bin/env python3
"""Independent exact bounded-simplex reference, using rational projections."""
import argparse
from fractions import Fraction as F
from itertools import combinations
import json
import math
from pathlib import Path
import random


def sub(a,b):return [x-y for x,y in zip(a,b)]
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def closest(vertices,point):
    best=None
    for n in range(1,len(vertices)+1):
        for chosen in combinations(vertices,n):
            w=sub(point,chosen[0]);directions=[sub(v,chosen[0]) for v in chosen[1:]]
            if n==1:c=[]
            elif n==2:
                length2=dot(directions[0],directions[0])
                if not length2:continue
                c=[dot(w,directions[0])/length2]
            else:
                u,v=directions;aa,b,cc=dot(u,u),dot(u,v),dot(v,v);det=aa*cc-b*b
                if det==0:continue
                wu,wv=dot(w,u),dot(w,v);c=[(wu*cc-wv*b)/det,(wv*aa-wu*b)/det]
            if any(x<0 for x in c) or sum(c)>1:continue
            residual=[w[d]-sum(c[k]*directions[k][d] for k in range(len(c))) for d in range(len(w))]
            ds=dot(residual,residual);best=ds if best is None else min(best,ds)
    return best


def generate(dim):
    rng=random.Random(87513+dim);cases=[]
    def add(vertices,q,tau):
        f=lambda p:list(map(F.from_float,map(float,p)))
        distance=closest(list(map(f,vertices)),f(q));threshold=F.from_float(tau)**2
        cases.append(dict(dim=len(vertices)-1,vertices=vertices,point=q,tau=tau,expected=int(distance<=threshold),tie=distance==threshold))
    for scale,anchor,aspect in [(1.,0.,1.),(1.,0.,1e-7),(2.**-40,0.,1.),(2.**40,0.,1.),(.01,1e9,1.),(1.,.1,1.)]:
        a=[anchor]*dim;b=a.copy();b[0]+=scale;c=a.copy();c[1]+=scale*aspect
        for vertices in [[a],[a,b]]+([[a,b,c]] if dim==3 else []):
            tau=scale*aspect*1e-6
            for weights in [[1/len(vertices)]*len(vertices),[1.]+[0.]*(len(vertices)-1),[-.25]+[1.25/(len(vertices)-1)]*(len(vertices)-1) if len(vertices)>1 else [1.]]:
                center=[sum(w*v[d] for w,v in zip(weights,vertices)) for d in range(dim)]
                for axis in range(dim):
                    for factor in [-1.5,-1.,-.999999,0.,.999999,1.,1.5]:
                        q=center.copy();q[axis]+=factor*tau
                        add(vertices,q,tau)
                        for direction in [-math.inf,math.inf]:
                            near=q.copy();near[axis]=math.nextafter(q[axis],direction)
                            if all(x==0 or abs(x)>=2.**-100 for x in near):add(vertices,near,tau)
            for _ in range(12):
                q=[anchor+scale*rng.uniform(-.25,1.25)*(aspect if d==1 else 1.) for d in range(dim)]
                add(vertices,q,tau)
            add(vertices,a.copy(),0.)
    if dim==3:
        for vs in [[[0.,0.,0.]]*3,[[0.,0.,0.],[1.,0.,0.],[1.,0.,0.]],[[0.,0.,0.],[1.,1.,1.],[.5,.5,.5]]]:
            for q in [[0.,0.,0.],[.5,0.,0.],[0.,1.,0.],[10.,10.,10.]]:
                for tau in [0.,.1,1.]:add(vs,q,tau)
    # Mixed exponents exercise dyadic alignment and degree-six arithmetic.
    for _ in range(100):
        values=[math.ldexp(rng.uniform(.5,1.),rng.randint(-99,100)) for i in range(4*dim+1)]
        vs=[values[i*dim:(i+1)*dim] for i in range(3)];q=values[3*dim:4*dim];tau=values[-1]
        for entity_dim in range(dim):add(vs[:entity_dim+1],q,tau)
    return cases


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dim',type=int,choices=[2,3],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cases=generate(a.dim);lines=[f'PUMIPIC_BOUNDED_V1 {a.dim} {len(cases)}']
    for c in cases:
        vs=c['vertices']+[c['vertices'][0]]*(3-len(c['vertices']))
        values=c['point']+sum(vs,[])+[c['tau']]
        lines.append(' '.join([str(c['dim']),str(c['expected'])]+[format(x,'.17g') for x in values]))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text('\n'.join(lines)+'\n')
    a.output.with_suffix('.json').write_text(json.dumps(dict(reference='Exact rational subsimplex projection on binary64 inputs',cases=cases),indent=2))

if __name__=='__main__':main()
