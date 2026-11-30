import sys,time
from pathlib import Path
import cv2,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fallguard.common import config,save_json
from fallguard.inference import Models
c=config();c.update(pose_provider='cpu',action_provider='cpu')
m=Models(c)
cap=cv2.VideoCapture('data/samples/walking.mp4');cap.set(cv2.CAP_PROP_POS_FRAMES,40)
ok,frame=cap.read();cap.release();assert ok
for _ in range(3):m.detect(frame)
times=[]
for _ in range(20):
    t=time.perf_counter();m.detect(frame);times.append((time.perf_counter()-t)*1000)
r={'pose_provider':m.pose.get_providers(),'median_ms':float(np.median(times)), 'p95_ms':float(np.percentile(times,95))}
save_json('reports/cpu-pose-benchmark.json',r);print(r)
