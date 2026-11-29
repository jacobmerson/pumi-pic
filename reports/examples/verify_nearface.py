#!/usr/bin/env python3
"""Exact offline source-validity check; never called by the tracer."""
from pathlib import Path
from fractions import Fraction as F
import json,re
p=Path(__file__).with_name('nearface-results.log');records=[]
def vec(x):return tuple(F.from_float(float(v)) for v in x)
def sub(a,b):return tuple(x-y for x,y in zip(a,b))
def det(a,b,c):return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
def bary(point,vertices):
 a,b,c,d=map(vec,vertices);u,v,w=sub(b,a),sub(c,a),sub(d,a);q=sub(vec(point),a);D=det(u,v,w);assert D>0
 l=[det(q,v,w)/D,det(u,q,w)/D,det(u,v,q)/D];return [1-sum(l),*l]
for line in p.read_text().splitlines():
 if not line.startswith('NEARFACE_DATA '):continue
 r=json.loads(line.split(' ',1)[1]);aa=bary(r['origin'],r['vertices']);bb=bary(r['destination'],r['vertices']);assert min(aa)>0 and min(bb)>0
 records.append(dict(face=r['face'],true_cell=r['true_cell'],origin_min_barycentric=str(min(aa)),destination_min_barycentric=str(min(bb)),origin_min_float=float(min(aa)),destination_min_float=float(min(bb))))
assert len(records)==6
print(json.dumps(dict(geometry='Stored binary64 endpoints strictly inside the same true unit-cube tetrahedron; exact rational determinant oracle',records=records),indent=2))
