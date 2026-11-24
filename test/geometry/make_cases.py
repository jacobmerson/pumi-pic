#!/usr/bin/env python3
"""Distinct geometric placements shared by the master and future entity drivers."""
from itertools import permutations,product
import hashlib,json
from pathlib import Path

OUT=Path(__file__).with_name('cases.json')
CASES=[]
def add(family,mesh,a,b,source,**kwargs):
    CASES.append(dict(id=f'{family}-{len(CASES):04d}',family=family,mesh=mesh,origin=list(a),target=list(b),physical_tolerance=kwargs.pop('physical_tolerance',1e-10),source=source,**kwargs))
def cube(dim,n=1):
    vertices=[list(map(float,corner)) for corner in product(range(n+1),repeat=dim)]
    vertices=[[x/n for x in p] for p in vertices];lookup={tuple(p):i for i,p in enumerate(product(range(n+1),repeat=dim))};cells=[]
    for base in product(range(n),repeat=dim):
        for order in permutations(range(dim)):
            point=list(base);cell=[lookup[tuple(point)]]
            for d in order:point[d]+=1;cell.append(lookup[tuple(point)])
            if sum(order[i]>order[j] for i in range(dim) for j in range(i+1,dim))%2:cell[-1],cell[-2]=cell[-2],cell[-1]
            cells.append(cell)
    return dict(kind='explicit',dim=dim,vertices=vertices,cells=cells)
def moved(mesh,scale=1.,offset=0.,aspect=1.,shear=0.,reflect=False):
    mesh=json.loads(json.dumps(mesh));dim=mesh['dim'];result=[]
    for p in mesh['vertices']:
        q=p[:];q[0]+=shear*p[1];q[-1]*=aspect
        if reflect:q[0]=-q[0]
        result.append([offset+scale*x for x in q])
    mesh['vertices']=result;return mesh
def mean(points):return [sum(p[d] for p in points)/len(points) for d in range(len(points[0]))]
def combo(a,b,t):return [x+t*(y-x) for x,y in zip(a,b)]

for dim in [2,3]:
 base=cube(dim)
 shapes=[('unit',1.,0.,1.,0.,False),('small',2.**-24,0.,1.,0.,False),('large',2.**24,0.,1.,0.,False),
         ('translated',1.,1024.,1.,0.,False),('far-small',.01,1e9,1.,0.,False),
         ('thin',1.,0.,2.**-24,0.,False),('rotated-thin',1.,0.,2.**-24,.5,False),
         ('reflected',1.,0.,1.,0.,True),('sheared',1.,.125,1.,.5,False)]
 for name,scale,offset,aspect,shear,reflect in shapes:
  mesh=moved(base,scale,offset,aspect,shear,reflect)
  for cell in mesh['cells']:
   vs=[mesh['vertices'][v] for v in cell];center=mean(vs)
   add(f'{dim}d-{name}-stationary',mesh,center,center,'test_search_correctness; entity_trace')
   add(f'{dim}d-{name}-interior',mesh,center,combo(center,vs[0],.25),'test_contained_segment; entity_exact')
   for count,kind in [(1,'vertex'),(2,'edge')]+([(3,'face')] if dim==3 else []):
    contact=mean(vs[:count])
    # True contacts, near-contact interior starts, and tiny forward/back tracks.
    add(f'{dim}d-{name}-{kind}',mesh,contact,center,'entity_trace; entity_adjacency')
    add(f'{dim}d-{name}-near-{kind}',mesh,combo(contact,center,2.**-24),combo(center,contact,-.25),'entity_adjacency; entity_recursive')
    add(f'{dim}d-{name}-short-{kind}',mesh,contact,combo(contact,center,2.**-32),'entity_recursive; test_search_correctness')
   face=mean(vs[:-1])
   add(f'{dim}d-{name}-crossing',mesh,center,combo(center,face,2.),'entity_edge_first; test_find_exit_face')
  # Different origins directed toward the same destination exercise trajectory
  # dependence rather than destination-only BCC selection.
  vs=mesh['vertices'];center=mean(vs)
  for v in vs[:2]:add(f'{dim}d-{name}-outside',mesh,combo(center,v,.25),combo(center,v,2.),'test_find_exit_face; test_find_exit_face_3D; entity_exact')

# Explicit 2D fan from Fuad's edge/triangle fixtures.
fan=dict(kind='explicit',dim=2,vertices=[[-5.,-5.],[-5.,5.],[5.,5.],[5.,-5.],[0.,0.]],cells=[[0,4,1],[1,4,2],[2,4,3],[3,4,0]])
for a,b in [([2.5,-3.],[0.,3.]),([-2.5,-3.],[0.,3.]),([2.5,3.],[2.5,-3.])]:
 add('fuad-2d-fan',fan,a,b,'test_line_edge_2d; test_find_exit_face; test_search_mesh_gmsh')

# Nonconvexity tests stop at the first boundary, never require exterior reentry.
lmesh=dict(kind='explicit',dim=2,vertices=[[0.,0.],[1.,0.],[2.,0.],[0.,1.],[1.,1.],[2.,1.],[0.,2.],[1.,2.]],cells=[[0,1,4],[0,4,3],[1,2,5],[1,5,4],[3,4,7],[3,7,6]])
for a,b in [([.5,1.25],[1.8,.3]),([.5,1.5],[1.5,.5]),([.5,1.75],[1.75,.5])]:
 add('nonconvex-first-boundary',lmesh,a,b,'search_nonconvex_segment; test_search_correctness',physical_tolerance=1e-10)

# Octahedral vertex star: eight tetrahedra meeting at one vertex.
star=dict(kind='explicit',dim=3,vertices=[[0.,0.,0.],[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.],[0.,-1.,0.],[0.,0.,1.],[0.,0.,-1.]],cells=[[0,x,y,z] for x in [1,2] for y in [3,4] for z in [5,6]])
for cell in star['cells']:
 if (1 if cell[1]==1 else -1)*(1 if cell[2]==3 else -1)*(1 if cell[3]==5 else -1)<0:cell[-1],cell[-2]=cell[-2],cell[-1]
for cell in star['cells']:
 center=mean([star['vertices'][v] for v in cell])
 add('octahedral-vertex-star',star,[0.,0.,0.],center,'entity hierarchy/proof geometry; vertex adjacency')
 add('octahedral-through-vertex',star,center,[-x for x in center],'entity hierarchy/proof geometry')

sliver=cube(2)
for p in sliver['vertices']:
 if p==[1.,0.]:p[:]=[.5,.5-2.**-34]
add('sliver-overlapping-vertex-band',sliver,[.5,.5-2.**-35],[.5,.75],'entity_failure/sliver',physical_tolerance=1e-12)

for dim in [2,3]:
 mesh=cube(dim,2)
 # A graded conformal mesh; internal nodes move together, retaining topology.
 for p in mesh['vertices']:p[0]=p[0]*.02 if p[0]<=.5 else .01+1.98*(p[0]-.5)
 a=mean([mesh['vertices'][v] for v in mesh['cells'][0]])
 b=mean([mesh['vertices'][v] for v in mesh['cells'][-1]])
 add(f'{dim}d-graded',mesh,a,b,'entity_exact/graded; recursive overlap regressions')
 for axis in range(dim):
  mesh=cube(dim);a=[.25]*dim;b=[.75]*dim;a[axis]=b[axis]=0.
  add(f'{dim}d-boundary-tangent',mesh,a,b,'entity_failure/tangent; entity_fuzz',physical_tolerance=1e-12)
  a=[.5]*dim;b=[.5]*dim;a[axis]=0.;b[axis]=-.25
  add(f'{dim}d-boundary-outward',mesh,a,b,'boundary handoff/reference cases')
  b[axis]=.25;add(f'{dim}d-boundary-inward',mesh,a,b,'boundary handoff/reference cases')

# Exact captured binary64 inputs, not population-dependent randomized tests.
add('captured-near-edge',dict(kind='file',dim=3,path='cube/7k.osh'),[18.887680337564333,38.93251706677065,38.930368214412653],[18.88790248127583,30.986506687317515,30.986196754518581],'test_segment_near_edge; particle 20359',seed=2303,physical_tolerance=1e-8)
for b in [[.12936649098227559,.9854357233975628,.070829869455285105],[-.253210090177244,5.2137322339756267,-.69795130544714878]]:
 add('captured-edge-progress',dict(kind='box',dim=3,subdivisions=16),[.171875,.515625,.15625],b,'entity_progress; edge_progress_case.json',physical_tolerance=1e-10)
add('captured-false-completion',dict(kind='box',dim=2,subdivisions=256),[.9895833333333333,.9986979166666666],[.9944651766417992,1.0011414323823784],'outside_destination_case.json',physical_tolerance=1e-10)

# Ray-versus-segment and endpoint cases get explicit identities for review.
for dim in [2,3]:
 mesh=cube(dim)
 for b in [[.375]*dim,[.5]*dim,[1.]*dim]:add(f'{dim}d-finite-segment-endpoint',mesh,[.25]*dim,b,'test_triangle_intersections; test_contained_segment')

# Preserve unique inputs; source/API variants are not different geometries.
unique={}
for case in CASES:
 key=json.dumps({k:case[k] for k in ['mesh','origin','target','physical_tolerance']},sort_keys=True)
 if key not in unique:unique[key]=case
 else:unique[key]['source']+='; '+case['source']
meshes={}
for case in unique.values():
 mesh=case['mesh'];key='mesh-'+hashlib.sha256(json.dumps(mesh,sort_keys=True).encode()).hexdigest()[:12];meshes[key]=mesh;case['mesh']=key
result=dict(version=1,meshes=meshes,contract='true inside/on-boundary starts; finite segment; first domain exit; no exterior reentry; explicit physical allowance',cases=list(unique.values()))
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(len(result['cases']),'distinct geometric queries')
