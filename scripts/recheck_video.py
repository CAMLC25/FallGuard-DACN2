import sys
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fallguard.common import config,save_json
from fallguard.video import run

c=config();rows=[]
profiles=[('cpu','cpu'),('directml','cpu'),('directml','directml')]
for i,(pose,action) in enumerate(profiles+profiles[::-1]):
    c.update(pose_provider=pose,action_provider=action)
    r=run('data/samples/walking.mp4',c,max_frames=90,report=f'reports/recheck-video-{i}.json')
    row={'pose':pose,'action':action,'fps':r['processing_fps'],'frames':r['frames'],
         'inference_mean_ms':r['inference_ms_mean'],'inference_p95_ms':r['inference_ms_p95'],
         'observations':r['person_observations'],'actions':r['actions']}
    rows.append(row);print(json.dumps(row,ensure_ascii=True),flush=True)
    save_json('reports/video-recheck.json',{'method':'Same first 90 MP4 frames, no output video, no external notifications, forward/reverse order; sequential profiles','runs':rows})
