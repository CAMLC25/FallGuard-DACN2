"""Exercise the real local HTTP entry point and model worker. No notification sends."""
import json
import sys
import time
from pathlib import Path
import httpx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fallguard.common import save_json

with httpx.Client(base_url='http://127.0.0.1:8000',timeout=15) as client:
    assert client.get('/health').json()['ok']
    assert 'text/html' in client.get('/').headers['content-type']
    response=client.post('/api/profiles',json={'name':'Hồ sơ kiểm thử API (không phải người dùng thật)'})
    response.raise_for_status(); profile=response.json()['id']
    response=client.post('/api/start',json={'video':'data/samples/walking.mp4','notify':False})
    response.raise_for_status()
    person=None
    for _ in range(100):
        state=client.get('/api/status').json()
        if state['error']: raise RuntimeError(state['error'])
        if state['people'] and state['timestamp']>=3:
            person=state['people'][0]['person'];break
        time.sleep(.2)
    assert person is not None,'No person observed through real HTTP flow'
    assert client.get('/frame.jpg').headers['content-type']=='image/jpeg'
    response=client.post('/api/gait/start',json={'profile':profile,'person':person})
    response.raise_for_status()
    time.sleep(5)
    response=client.post('/api/gait/stop');response.raise_for_status()
    gait=response.json()
    client.post('/api/stop').raise_for_status()
    for _ in range(50):
        state=client.get('/api/status').json()
        if state['state']!='Đang xử lý':break
        time.sleep(.2)
    assert state['error'] is None
    assert any(row['profile']==profile for row in client.get('/api/gait').json())
    models=client.get('/api/models').json()
    result={'http_entrypoint':'http://127.0.0.1:8000','health':'passed','html':'passed','real_mp4_model_worker':'passed',
            'jpeg':'passed','profile_id':profile,'person':person,'gait':gait,'stop_status':state['state'],
            'model_reports':list(models['reports']), 'notifications':'disabled',
            'browser_visual_check':'not performed by this HTTP script'}
    save_json('reports/dashboard-smoke.json',result)
    print(json.dumps(result,ensure_ascii=True,indent=2))
