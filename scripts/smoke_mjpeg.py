"""Run against an isolated app server; verify multiple JPEG frames arrive over one HTTP response."""
import sys
import time
from pathlib import Path
import httpx
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fallguard.common import save_json
base='http://127.0.0.1:8001'
with httpx.Client(base_url=base,timeout=60) as client:
    client.post('/api/start',json={'video':'data/samples/walking.mp4','notify':False}).raise_for_status()
    try:
        started=time.perf_counter();count=0;buffer=b''
        with client.stream('GET','/stream.mjpg') as response:
            response.raise_for_status()
            assert 'multipart/x-mixed-replace' in response.headers['content-type']
            for chunk in response.iter_bytes():
                buffer+=chunk
                while b'\xff\xd9\r\n' in buffer:
                    jpeg,buffer=buffer.split(b'\xff\xd9\r\n',1)
                    assert b'\xff\xd8' in jpeg
                    count+=1
                if count>=5:break
        result={'jpeg_frames':count,'single_http_response':True,'seconds_including_model_startup':time.perf_counter()-started}
        save_json('reports/mjpeg-smoke.json',result);print(result)
    finally:
        client.post('/api/stop').raise_for_status()
