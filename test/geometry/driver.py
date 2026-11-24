#!/usr/bin/env python3
"""Run geometric fixtures through the public search API; failed cases stay failed."""
from fractions import Fraction as F
import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from oracle import MeshReference,bits,check

class Worker:
    def __init__(self,binary,backend,data_dir=None,timeout=60):
        self.binary=str(Path(binary).resolve());self.backend=backend;self.data_dir=data_dir;self.timeout=timeout
        self.process=None;self.serial=0;self.mesh_key=None;self.reference=None;self.tail=deque(maxlen=40)
    def close(self):
        if self.process:
            try:self.process.stdin.close();self.process.wait(timeout=3)
            except (OSError,subprocess.TimeoutExpired):self.process.kill();self.process.wait()
            self.process=None
    def start(self):
        self.close();self.mesh_key=None;self.answers=queue.Queue()
        self.process=subprocess.Popen([self.binary,self.backend],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1,env=dict(os.environ,OMP_NUM_THREADS='2',OMP_PROC_BIND='false'))
        process,answers=self.process,self.answers
        def stdout():
            try:
                for line in process.stdout:
                    if line.startswith('GEOMETRY_REPLY '):answers.put(json.loads(line.split(' ',1)[1]))
                    else:self.tail.append(line.rstrip())
            finally:answers.put(None)
        def stderr():
            for line in process.stderr:self.tail.append(line.rstrip())
        threading.Thread(target=stdout,daemon=True).start();threading.Thread(target=stderr,daemon=True).start()
    def request(self,command):
        if self.process is None or self.process.poll() is not None:self.start()
        self.serial+=1
        try:
            self.process.stdin.write(command.format(request=self.serial)+'\n');self.process.stdin.flush()
            reply=self.answers.get(timeout=self.timeout)
            if reply is None:raise RuntimeError('worker exited: '+'\n'.join(self.tail))
            if reply['request']!=self.serial:raise RuntimeError('protocol request mismatch')
            if not reply.get('ok'):raise ValueError(reply.get('error','worker error'))
            return reply
        except (OSError,queue.Empty,RuntimeError):self.close();raise
    def load(self,mesh):
        key=json.dumps(mesh,sort_keys=True)
        if self.process is None or self.process.poll() is not None:self.start()
        if self.mesh_key==key:return self.reference
        kind=mesh['kind'];dim=mesh.get('dim',3)
        if kind=='file':
            if self.data_dir is None:raise ValueError('--data-dir is required for file fixtures')
            command='F {request} '+json.dumps(str(self.data_dir/mesh['path']))
        elif kind=='box':
            matrix=mesh.get('matrix',[[float(r==c) for c in range(dim)] for r in range(dim)])
            offset=mesh.get('offset',[0.]*dim)
            command=' '.join(['B','{request}',str(dim),str(mesh.get('subdivisions',1)),*[bits(x) for row in matrix for x in row],*map(bits,offset)])
        else:
            vertices=mesh['vertices'];cells=mesh['cells']
            command=' '.join(['M','{request}',str(dim),str(len(vertices)),str(len(cells)),*[bits(x) for p in vertices for x in p],*[str(v) for cell in cells for v in cell]])
        export=self.request(command);self.reference=MeshReference(export);self.mesh_key=key;return self.reference
    def evaluate(self,case):
        ref=self.load(case['mesh'])
        def coordinate(spec):
            if isinstance(spec,list):return spec
            ids=ref.cells[spec.get('cell',0)]
            weights=spec.get('weights',[1./len(ids)]*len(ids))
            return [float(sum(ref.vertices[v][d]*F(weight) for v,weight in zip(ids,weights))) for d in range(ref.dim)]
        case=dict(case,origin=coordinate(case['origin']),target=coordinate(case['target']))
        facts=ref.segment(case['origin'],case['target'])
        seed=case.get('seed',facts['starts'][0]);assert seed in facts['starts'],'fixture seed is not a true containing cell'
        command=' '.join(['Q','{request}',str(seed),str(int(case.get('record_intersections',True))),*map(bits,case['origin']),*map(bits,case['target'])])
        reply=self.request(command);errors,facts=check(case,reply,ref)
        return errors,reply,dict(exit=str(facts['exit']),containing_destination=facts['targets'],candidate_intervals=len(facts['intervals']))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('worker');p.add_argument('--corpus',type=Path,default=Path(__file__).with_name('cases.json'))
    p.add_argument('--no-output',action='store_true');p.add_argument('--backend',choices=['csr','scs','dps'],default='csr');p.add_argument('--data-dir',type=Path);p.add_argument('--family');p.add_argument('--case');p.add_argument('--output',type=Path)
    args=p.parse_args();corpus=json.loads(args.corpus.read_text());worker=Worker(args.worker,args.backend,args.data_dir)
    cases=[dict(c,mesh=corpus.get('meshes',{}).get(c['mesh'],c['mesh'])) if isinstance(c['mesh'],str) else c for c in corpus['cases'] if (not args.family or c['family']==args.family) and (not args.case or c['id']==args.case)]
    if not cases:p.error('no cases selected')
    if args.no_output:cases=[dict(c,record_intersections=False) for c in cases]
    results=[]
    try:
        for case in cases:
            started=time.monotonic()
            try:errors,reply,reference=worker.evaluate(case)
            except Exception as error:errors=['worker_or_fixture_error'];reply=dict(error=str(error));reference=None
            row=dict(id=case['id'],family=case['family'],errors=errors,reply=reply,reference=reference,seconds=time.monotonic()-started)
            results.append(row)
            if errors:print('GEOMETRY_FAILURE '+json.dumps(row,sort_keys=True),flush=True)
        record=dict(backend=args.backend,worker_sha256=hashlib.sha256(Path(args.worker).read_bytes()).hexdigest(),corpus_sha256=hashlib.sha256(args.corpus.read_bytes()).hexdigest(),cases=len(cases),failures=sum(bool(r['errors']) for r in results),results=results)
        if args.output:args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(record,indent=2)+'\n')
        print('GEOMETRY_SUMMARY '+json.dumps({k:v for k,v in record.items() if k!='results'}),flush=True)
        return int(record['failures']!=0)
    finally:worker.close()
if __name__=='__main__':raise SystemExit(main())
