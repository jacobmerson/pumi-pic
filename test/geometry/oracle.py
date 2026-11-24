"""Exact rational geometry on the actual binary64 mesh exported by the worker."""
from fractions import Fraction as F
from itertools import combinations
import math
import struct


def bits(x):return struct.pack('>d',float(x)).hex()
def real(x):return struct.unpack('>d',bytes.fromhex(x))[0]
def solve(matrix,rhs):
    a=[list(row)+[value] for row,value in zip(matrix,rhs)];n=len(a)
    for c in range(n):
        pivot=next((r for r in range(c,n) if a[r][c]),None)
        if pivot is None:raise ValueError('degenerate simplex')
        a[c],a[pivot]=a[pivot],a[c];den=a[c][c];a[c]=[x/den for x in a[c]]
        for r in range(n):
            if r!=c:
                scale=a[r][c];a[r]=[x-scale*y for x,y in zip(a[r],a[c])]
    return [row[-1] for row in a]

def barycentric(vertices,point):
    dim=len(point);a=vertices[0]
    rest=solve([[vertices[c+1][r]-a[r] for c in range(dim)] for r in range(dim)],[point[r]-a[r] for r in range(dim)])
    return [1-sum(rest),*rest]

def distance2(vertices,point):
    """Projection over every closed subsimplex; handles collapsed primitives."""
    best=None
    for size in range(1,len(vertices)+1):
        for chosen in combinations(vertices,size):
            w=[x-y for x,y in zip(point,chosen[0])]
            u=[[x-y for x,y in zip(v,chosen[0])] for v in chosen[1:]]
            dot=lambda a,b:sum(x*y for x,y in zip(a,b))
            try:c=solve([[dot(a,b) for b in u] for a in u],[dot(a,w) for a in u]) if u else []
            except ValueError:continue
            if any(x<0 for x in c) or sum(c)>1:continue
            residual=[w[d]-sum(x*v[d] for x,v in zip(c,u)) for d in range(len(point))]
            value=dot(residual,residual);best=value if best is None else min(best,value)
    if best is None:raise ValueError('empty primitive')
    return best

class MeshReference:
    def __init__(self,export):
        self.dim=export['dim'];self.raw=[[real(v) for v in p] for p in export['vertices']]
        self.vertices=[list(map(F.from_float,p)) for p in self.raw];self.cells=export['cells']
        self.boxes=[[(min(self.raw[v][d] for v in cell),max(self.raw[v][d] for v in cell)) for d in range(self.dim)] for cell in self.cells]
    def segment(self,origin,target):
        a=list(map(F.from_float,origin));b=list(map(F.from_float,target));intervals=[];starts=[];targets=[]
        bounds=[(min(x,y),max(x,y)) for x,y in zip(origin,target)]
        for cell,(ids,box) in enumerate(zip(self.cells,self.boxes)):
            # Comparisons between input floats are exact. This broad phase cannot
            # exclude a true segment/simplex overlap, even for grazing tracks.
            if any(hi<qlo or qhi<lo for (lo,hi),(qlo,qhi) in zip(box,bounds)):continue
            vertices=[self.vertices[v] for v in ids]
            x,y=barycentric(vertices,a),barycentric(vertices,b)
            if min(x)>=0:starts.append(cell)
            if min(y)>=0:targets.append(cell)
            lo,hi,valid=F(0),F(1),True
            for u,v in zip(x,y):
                slope=v-u
                if slope>0:lo=max(lo,-u/slope)
                elif slope<0:hi=min(hi,-u/slope)
                elif u<0:valid=False
            if valid and lo<=hi:intervals.append((lo,hi,cell))
        if not starts:raise ValueError('origin is outside the represented mesh')
        end=F(0)
        for lo,hi,_ in sorted(intervals):
            if lo>end:break
            end=max(end,hi)
        return dict(exit=end,starts=starts,targets=targets,intervals=intervals)

def check(case,reply,reference):
    origin=case['origin'];target=case['target'];facts=reference.segment(origin,target)
    errors=[]
    if not reply.get('ok'):return ['worker_error'],facts
    if not reply['found']:errors.append('unfinished')
    if reply['active']!=1:errors.append('particle_conservation')
    if [real(v) for v in reply['origin_after']]!=origin:errors.append('origin_modified')
    if [real(v) for v in reply['target_after']]!=target:errors.append('destination_modified')
    # The physical allowance is explicit fixture data, never derived from the
    # production predicate or enlarged to make a failing result pass.
    magnitude=[x for p in reference.raw for x in p]+origin+target
    roundoff=64*max(math.ulp(x) for x in magnitude)
    allowance=F.from_float(max(case.get('physical_tolerance',0.),roundoff))
    final=[list(map(lambda v:F.from_float(real(v)),p)) for p in reply['parent_vertices']]
    contact=reply['face']>=0 or reply['parent']==-1
    if not contact:
        if not final or distance2(final,list(map(F.from_float,target)))>allowance**2:errors.append('destination_not_in_parent')
        if facts['exit']<1:
            exact_point=[F(x)+facts['exit']*(F(y)-F(x)) for x,y in zip(origin,target)]
            # A gap of positive physical length is a real first-domain exit.
            remaining=sum((F(y)-x)**2 for x,y in zip(exact_point,target))
            if remaining>allowance**2:errors.append('false_completion')
    elif case.get('record_intersections',True):
        observed=[F.from_float(real(v)) for v in reply['point']]
        expected=[F(x)+facts['exit']*(F(y)-F(x)) for x,y in zip(origin,target)]
        if len(observed)!=reference.dim or sum((x-y)**2 for x,y in zip(observed,expected))>allowance**2:errors.append('wrong_first_exit')
        face=[list(map(lambda v:F.from_float(real(v)),p)) for p in reply['face_vertices']]
        if not face or len(observed)!=reference.dim or distance2(face,observed)>allowance**2:errors.append('exit_not_on_reported_face')
        if facts['exit']==1 and facts['targets']:
            # Destination on the boundary permits contact; an interior point
            # cannot be replaced by a hit on an infinite extension of the ray.
            if face and distance2(face,list(map(F.from_float,target)))>allowance**2:errors.append('ray_instead_of_segment')
    elif facts['exit']==1 and facts['targets']:errors.append('false_exit')
    return sorted(set(errors)),facts
