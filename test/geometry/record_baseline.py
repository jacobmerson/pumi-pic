#!/usr/bin/env python3
"""Record strict CTest geometric outcomes for a build; preserve CTest exit status."""
import argparse,hashlib,json,os
from pathlib import Path
import shutil,subprocess

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--jobs',type=int,default=1);p.add_argument('--threads',type=int,default=2);p.add_argument('--ctest',default=shutil.which('ctest'))
 a=p.parse_args()
 if not a.ctest or a.jobs<1 or a.threads<1:p.error('ctest and positive jobs/threads are required')
 a.output.mkdir(parents=True,exist_ok=True)
 command=[a.ctest,'--test-dir',str(a.build_dir.resolve()),'-L','geometry','--output-on-failure','-j',str(a.jobs)]
 with (a.output/'ctest.log').open('w') as log:r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS=str(a.threads),OMP_PROC_BIND='false'))
 records={}
 for path in (a.build_dir/'test').glob('geometry-*.json'):
  data=json.loads(path.read_text());rows=data.get('results',[])
  records[path.name]=dict(cases=data.get('cases'),failures=data.get('failures'),failed_cases=[dict(id=v.get('id',v.get('case')),errors=v['errors']) for v in rows if v.get('errors')])
 source=Path(__file__).resolve().parent
 result=dict(ctest_returncode=r.returncode,command=command,threads=a.threads,source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},records=records)
 (a.output/'results.json').write_text(json.dumps(result,indent=2)+'\n');print('GEOMETRY_BASELINE',r.returncode,a.output/'results.json',flush=True)
 return r.returncode
if __name__=='__main__':raise SystemExit(main())
