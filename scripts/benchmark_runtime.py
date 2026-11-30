"""Same real frame/pose input, warm-up excluded, alternating provider measurements."""
import sys
import time
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fallguard.adapters import adapters
from fallguard.common import config,save_json
from fallguard.inference import Models

cfg=config()
devices=adapters()
nvidia=next(d for d in devices if 'RTX 4060' in d['name'])
cfg['dml_device_id']=nvidia['device_id']
cap=cv2.VideoCapture('data/samples/walking.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES,40)
ok,frame=cap.read(); cap.release()
assert ok
rows=[]
for action in ['directml','cpu','cpu','directml']:
    cfg['pose_provider']='directml';cfg['action_provider']=action
    models=Models(cfg)
    for _ in range(3): boxes,poses=models.detect(frame)
    assert len(poses)
    sequence=np.repeat(poses[0][None],30,axis=0)
    for _ in range(3): models.classify(sequence)
    pose_ms=[];action_ms=[]
    for _ in range(20):
        tick=time.perf_counter();models.detect(frame);pose_ms.append((time.perf_counter()-tick)*1000)
        tick=time.perf_counter();models.classify(sequence);action_ms.append((time.perf_counter()-tick)*1000)
    rows.append({'action_provider':action,'pose_provider':models.pose.get_providers(),
                 'action_actual':models.action.get_providers(),
                 'pose_median_ms':float(np.median(pose_ms)),'action_median_ms':float(np.median(action_ms))})
    print(rows[-1],flush=True)
    del models
save_json('reports/runtime-provider-benchmark.json',{'adapters':devices,'selected':nvidia,'runs':rows,
          'input':'OpenCV walking frame 40; repeated real pose window; warmup excluded'})
