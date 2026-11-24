#!/usr/bin/env python3
"""Record an API baseline across backends; retain strict per-case failures."""
import argparse,json,os
from pathlib import Path
import subprocess,sys

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('worker');p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--backends',nargs='+',default=['csr','scs','dps']);p.add_argument('--family');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 records=[]
 for backend in a.backends:
  cmd=[sys.executable,str(Path(__file__).with_name('driver.py')),a.worker,'--backend',backend,'--data-dir',str(a.data_dir),'--output',str(a.output/(backend+'.json'))]
  if a.family:cmd+=['--family',a.family]
  with (a.output/(backend+'.log')).open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='2',OMP_PROC_BIND='false'))
  record=json.loads((a.output/(backend+'.json')).read_text()) if (a.output/(backend+'.json')).exists() else {}
  records.append(dict(backend=backend,returncode=r.returncode,cases=record.get('cases'),failures=record.get('failures')))
  (a.output/'summary.json').write_text(json.dumps(records,indent=2));print('GEOMETRY_BACKEND',records[-1],flush=True)
 return int(any(r['returncode'] for r in records))
if __name__=='__main__':raise SystemExit(main())
