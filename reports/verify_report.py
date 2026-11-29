#!/usr/bin/env python3
"""Check the reported concrete cases and illustrative quality arithmetic."""
from pathlib import Path
import json,math,re
root=Path(__file__).resolve().parent
rows=[]
for line in (root/'examples/tangency-results.log').read_text().splitlines():
 fields=dict(re.findall(r'(\w+)=([^\s]+)',line))
 if not fields:continue
 assert fields['cache']=='1',fields
 row={k:float(fields[k]) for k in ('shift','alpha','face_inner','plane_error','gate_ratio')};row['status']=int(fields['status'])
 assert math.isclose(row['gate_ratio'],4*row['plane_error']/row['face_inner'],rel_tol=1e-14)
 if row['gate_ratio']*(1+2**-48)<=1:assert row['status']==1,row
 rows.append(row)
assert len(rows)==12
base=next(r for r in rows if r['shift']==0 and r['alpha']==1e-8)
bad=next(r for r in rows if r['shift']==1e6 and r['alpha']==1e-8)
fixed=next(r for r in rows if r['shift']==1e6 and r['alpha']==1e-4)
assert base['status']==fixed['status']==1 and bad['status']==-1
print(json.dumps(dict(cases=rows,geometric_locality_illustration=[dict(kappa=k,left_side=4*k*(1+2*k)**2*1e-8) for k in (math.sqrt(6),10,40,100)],result='Recorded audit and illustrative arithmetic verified; not a formal code proof'),indent=2))
