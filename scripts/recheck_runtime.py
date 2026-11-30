"""Matched-input, reverse-order comparison; preserve previous benchmark evidence."""
import gc
import subprocess
import sys
import time
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fallguard.adapters import adapters
from fallguard.common import config,save_json,sha256
from fallguard.inference import Models

def gpu():
    r=subprocess.run(['nvidia-smi','--query-gpu=name,pstate,utilization.gpu,memory.used,clocks.current.graphics,power.draw','--format=csv'],capture_output=True,text=True,timeout=10)
    return r.stdout.strip()

def stats(values):
    return {'median_ms':float(np.median(values)),'p95_ms':float(np.percentile(values,95)), 'mean_ms':float(np.mean(values))}

c=config(); devices=adapters()
c['dml_device_id']=next(d['device_id'] for d in devices if 'RTX 4060' in d['name'])
cap=cv2.VideoCapture('data/samples/walking.mp4');cap.set(cv2.CAP_PROP_POS_FRAMES,40)
ok,frame=cap.read();cap.release();assert ok
c.update(pose_provider='cpu',action_provider='cpu')
reference=Models(c);_,poses=reference.detect(frame);assert len(poses)
sequence=np.repeat(poses[0][None],30,axis=0)
reference_probability=reference.classify(sequence)[1]
del reference;gc.collect()
report={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'adapters':devices,
        'method':'Identical walking frame 40 and identical repeated real pose for every profile. 10 warmups, 30 measured calls per model. Forward then reverse order. Not end-to-end FPS.',
        'pose_sha256':sha256(c['pose_model']),'action_sha256':sha256(c['action_model']), 'runs':[]}
profiles=[('cpu','cpu'),('directml','cpu'),('directml','directml')]
for pose,action in profiles+profiles[::-1]:
    c.update(pose_provider=pose,action_provider=action)
    before=gpu();m=Models(c)
    for _ in range(10):m.detect(frame);m.classify(sequence)
    pt=[];at=[]
    for _ in range(30):
        tick=time.perf_counter();m.detect(frame);pt.append((time.perf_counter()-tick)*1000)
        tick=time.perf_counter();_,prob=m.classify(sequence);at.append((time.perf_counter()-tick)*1000)
    row={'pose':pose,'action':action,'pose_actual':m.pose.get_providers(),'action_actual':m.action.get_providers(),
         'pose_timing':stats(pt),'action_timing':stats(at),'gpu_before':before,'gpu_after':gpu(),
         'action_probability_max_abs_difference_vs_cpu':float(np.abs(prob-reference_probability).max())}
    report['runs'].append(row);save_json('reports/runtime-recheck.json',report)
    print({k:v for k,v in row.items() if not k.startswith('gpu')},flush=True)
    del m;gc.collect()
