"""Exact placements from adjacency/entry-edge/uncertainty prototype tests."""
from itertools import permutations,product,combinations
import json,math
from pathlib import Path
cases=[]
def cube(dim,n=1):
 corners=list(product(range(n+1),repeat=dim));ids={p:i for i,p in enumerate(corners)};cells=[]
 for base in product(range(n),repeat=dim):
  for order in permutations(range(dim)):
   p=list(base);cell=[ids[tuple(p)]]
   for d in order:p[d]+=1;cell.append(ids[tuple(p)])
   if sum(order[i]>order[j] for i in range(dim) for j in range(i+1,dim))%2:cell[-1],cell[-2]=cell[-2],cell[-1]
   cells.append(cell)
 return dict(kind='explicit',dim=dim,vertices=[[v/n for v in p] for p in corners],cells=cells)
def mean(vs):return [sum(v[d] for v in vs)/len(vs) for d in range(len(vs[0]))]
def add(family,m,a,b,source,**extra):cases.append(dict(id=f'{family}-{len(cases):04d}',family=family,mesh=m,origin=a,target=b,physical_tolerance=1e-10,source=source,**extra))
for shape in range(6):
 m=cube(2)
 for p in m['vertices']:
  x,y=p
  p[:]=[x,y] if shape==0 else ([-x,y] if shape==1 else ([x,2.**-24*y] if shape==2 else ([-x,2.**-24*y] if shape==3 else ([1048576+x,1048576+y] if shape==4 else [.75*x-.5*y+.125,.5*x+.75*y-.25]))))
 for cell in m['cells']:
  vs=[m['vertices'][v] for v in cell]
  for opposite in range(3):
   edge=[vs[v] for v in range(3) if v!=opposite]
   for t in [.25,.5,.75]:
    a=[x+t*(y-x) for x,y in zip(*edge)]
    targets=[mean(vs),vs[opposite]]+[mean([vs[v] for v in range(3) if v!=other]) for other in range(3) if other!=opposite]
    for kind,p in enumerate(targets):
     b=p if kind==0 else [2*y-x for x,y in zip(a,p)]
     add('entry-edge-chords',m,a,b,'entity_edge_first: six transforms, every entry edge, endpoints/other edges')
for dim in [2,3]:
 m=cube(dim,2)
 for cell in m['cells']:
  vs=[m['vertices'][v] for v in cell];center=mean(vs);a=vs[0]
  u=[x-y for x,y in zip(vs[1],a)];v=[x-y for x,y in zip(vs[2],a)]
  nu=math.sqrt(sum(x*x for x in u));nv=math.sqrt(sum(x*x for x in v));w=[x/nu+y/nv for x,y in zip(u,v)];nw=math.sqrt(sum(x*x for x in w))
  point=[x+.06*y/nw for x,y in zip(a,w)]
  add('hierarchy-descendant-overlap',m,point,center,'entity_recursive descendant bands',association_tolerances=[.0625,.015625]+([.0078125] if dim==3 else []))
  for count in range(1,dim+1):
   ids=cell[:count];contact=mean([m['vertices'][v] for v in ids])
   other=next((c for c in m['cells'] if c!=cell and all(v in c for v in ids)),None)
   if other is None:continue
   start=[x+1e-12*(y-x) for x,y in zip(contact,center)];target=mean([m['vertices'][v] for v in other])
   add('near-contact-positive-piece',m,start,target,'entity_adjacency near entity retains true initial path')
 # Original rotated/thin exact-reference geometries, rather than only shears.
 for aspect in [1.,1e-7]:
  m=cube(dim,2)
  for p in m['vertices']:
   x,y=p[:2];y*=aspect if dim==2 else 1.;p[0]=.8*x-.6*y;p[1]=.6*x+.8*y
   if dim==3:p[2]*=aspect
  for cell in m['cells'][:4]:
   a=mean([m['vertices'][v] for v in cell]);b=mean([m['vertices'][v] for v in m['cells'][-1]])
   add('rotated-conditioning',m,a,b,'entity_exact rotated/rotated-thin')
 # Endpoint displaced a few representable values across an internal plane.
 m=cube(dim)
 cell=m['cells'][0];vs=[m['vertices'][v] for v in cell];a=mean(vs)
 for face in combinations(cell,dim):
  if sum(all(v in c for v in face) for c in m['cells'])!=2:continue
  target=mean([m['vertices'][v] for v in face]);axis=next(d for d in range(dim) if target[d]!=a[d]);toward=math.inf if target[axis]>a[axis] else -math.inf
  for _ in range(8):target[axis]=math.nextafter(target[axis],toward)
  add('ulp-plane-endpoint',m,a,target,'entity_failure ambiguous endpoint checkpoint');break
# Deduplicate geometry, keeping prototype provenance.
unique={};meshes={}
import hashlib
for case in cases:
 key=json.dumps({k:case[k] for k in ['mesh','origin','target']},sort_keys=True)
 if key in unique:continue
 mesh=case['mesh'];name='mesh-'+hashlib.sha256(json.dumps(mesh,sort_keys=True).encode()).hexdigest()[:12];meshes[name]=mesh;case['mesh']=name;unique[key]=case
Path(__file__).with_name('additional_cases.json').write_text(json.dumps(dict(version=1,meshes=meshes,cases=list(unique.values())),indent=2)+'\n')
print(len(unique),'additional prototype placements')
