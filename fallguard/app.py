"""Local FastAPI dashboard. No camera starts until the user selects a source."""
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import asyncio
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
import threading
import time
from typing import Literal
from urllib.parse import unquote
import anyio
import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.requests import ClientDisconnect
from .common import ROOT, config
from .gait import GaitSession
from .notifications import play_alert_sound, send_telegram_text, telegram_configured
from .storage import Store
from .video import run


DEMO_VIDEOS = (
    ('data/samples/walking.mp4', 'Đi bộ ngoài trời', ''),
    ('data/evaluation/gmdcsa24/holdout/subject-01-fall-14.mp4', 'Té ngã · thử cảnh báo',
     'Kiểm tra lịch sử cảnh báo. Bật thông báo cho phiên nếu muốn thử Telegram.'),
    ('data/evaluation/gmdcsa24/subject-02-adl-21.mp4', 'Cúi nhặt đồ · ca đối chứng', ''),
    ('data/evaluation/mcfd/chute06-cam8-30fps.mp4', 'Đi bộ rồi ngã · theo dõi nhiều người',
     'Đoạn đi bộ đã đối chiếu mốc tiếp đất nằm trong khoảng 15,5–19,9 giây.'),
)
VIDEO_SUFFIXES = ('.mp4', '.avi')


class Monitor:
    def __init__(self):
        self.cfg = config(ROOT/'configs/runtime.json')
        self.store = Store(self.cfg['database'])
        self.lock = threading.RLock()
        self.telegram_test_lock = threading.Lock()
        self.stop = threading.Event()
        self.worker = None
        self.jpeg = None
        self.frame_version = 0
        self.people = []
        self.status = 'Chưa chọn nguồn'
        self.error = None
        self.source = None
        self.t = 0.
        self.gait = None

    def notification_preferences(self):
        defaults = {channel: bool(self.cfg.get(channel, False)) for channel in ('bell', 'telegram')}
        return self.store.setting('notifications', defaults)

    def frame(self, image, people, poses, timestamp):
        ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.lock:
            self.jpeg = jpeg.tobytes() if ok else None
            self.frame_version += 1
            self.people, self.t = people, timestamp
            if self.gait:
                self.gait.observe(timestamp, poses.get(self.gait.person))
        # Pace dashboard file playback; benchmark CLI deliberately processes as fast as possible.
        if self.playback and self.origin is not None:
            self.stop.wait(max(0, timestamp-self.source_origin-(time.monotonic()-self.origin)))
        elif self.playback:
            self.origin, self.source_origin = time.monotonic(), timestamp

    def start(self, source, notify=False, *, display_name=None, cleanup=None):
        with self.lock:
            if self.worker and self.worker.is_alive():
                raise ValueError('Dừng phiên hiện tại trước khi đổi nguồn')
            if isinstance(source, str) and (not Path(source).is_file() or Path(source).suffix.lower() not in VIDEO_SUFFIXES):
                raise ValueError('Cần đường dẫn MP4/AVI tồn tại trên máy')
            self.cfg = config(ROOT/'configs/runtime.json')
            self.cfg['database'] = self.store.path
            self.cfg['alert_mode'] = 'repo_risk'
            self.cfg.update(self.notification_preferences())
            self.stop.clear(); self.error = None; self.people = []; self.jpeg = None; self.gait = None
            self.source, self.t = display_name or source, 0.
            self.playback, self.origin = isinstance(source, str), None
            self.status = 'Đang nạp mô hình'
            def work():
                try:
                    self.status = 'Đang xử lý'
                    report = run(source, self.cfg, notify=notify, on_frame=self.frame, stop=self.stop,
                                 report='reports/dashboard-video.json')
                    self.store.save_session({
                        'id': report['session'], 'source': display_name or (
                            f'Webcam {source}' if isinstance(source, int) else Path(source).name),
                        'recorded_utc': datetime.now(timezone.utc).isoformat(), 'frames': report['frames'],
                        'processing_fps': report['processing_fps'], 'alerts': len(report['alerts']),
                    })
                    self.status = 'Đã kết thúc'
                except Exception as e:
                    self.error = str(e); self.status = 'Không thể chạy'
                finally:
                    try:
                        with self.lock:
                            if self.gait:
                                self.finish_gait()
                    finally:
                        if cleanup:
                            cleanup()
            self.worker = threading.Thread(target=work, daemon=True)
            self.worker.start()

    def finish_gait(self):
        if not self.gait:
            raise ValueError('Chưa bắt đầu lượt đo')
        result = self.gait.finish(self.t)
        result['recorded_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        result.pop('profile', None)
        self.store.save_gait(self.gait.profile, result)
        self.gait = None
        return result


def create_app():
    monitor = Monitor()
    @asynccontextmanager
    async def lifespan(app):
        yield
        monitor.stop.set()
        if monitor.worker:
            monitor.worker.join(timeout=15)
    app = FastAPI(title='Theo dõi té ngã', lifespan=lifespan)
    app.state.monitor = monitor

    # Bind to 127.0.0.1. Also reject cross-origin control requests from unrelated websites.
    @app.middleware('http')
    async def local_origin(request, call_next):
        host = request.headers.get('host', '')
        origin = request.headers.get('origin')
        if host.split(':')[0] not in ('127.0.0.1','localhost','testserver'):
            return Response(status_code=403)
        if origin and origin not in (f'http://{host}', f'https://{host}'):
            return Response(status_code=403)
        return await call_next(request)

    @app.get('/')
    def index(): return FileResponse(ROOT/'frontend/index.html')

    @app.get('/api/demo-videos')
    def demo_videos():
        return [{'path': path, 'label': label, 'hint': hint} for path, label, hint in DEMO_VIDEOS
                if (ROOT / path).is_file()]

    @app.get('/health')
    def health(): return {'ok': True}

    @app.get('/api/status')
    def status():
        with monitor.lock:
            active = monitor.worker is not None and monitor.worker.is_alive()
            return {'state': monitor.status, 'error': monitor.error, 'people': monitor.people,
                    'alert_mode': 'repo_risk', 'active': active,
                    'stopping': active and monitor.stop.is_set(), 'source': monitor.source,
                    'frame_version': monitor.frame_version if monitor.jpeg is not None else None,
                    'providers_requested': {name: monitor.cfg.get(f'{name}_provider', monitor.cfg['provider'])
                                            for name in ('pose', 'action')},
                    'timestamp': monitor.t, 'gait_active': monitor.gait is not None,
                    'missing_models': [str(p) for p in [monitor.cfg['pose_model'], monitor.cfg['action_model']] if not Path(p).exists()]}

    @app.get('/frame.jpg')
    def frame():
        with monitor.lock:
            if monitor.jpeg is None: return Response(status_code=204)
            return Response(monitor.jpeg,media_type='image/jpeg',headers={'Cache-Control':'no-store'})

    @app.get('/stream.mjpg')
    async def stream():
        async def frames():
            previous = -1
            while True:
                with monitor.lock:
                    version, jpeg = monitor.frame_version, monitor.jpeg
                if jpeg is not None and version != previous:
                    previous = version
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                           + str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                await asyncio.sleep(.005)
        return StreamingResponse(frames(), media_type='multipart/x-mixed-replace; boundary=frame',
                                 headers={'Cache-Control':'no-store','X-Accel-Buffering':'no'})

    class Source(BaseModel):
        video: str | None = None
        camera: int | None = Field(default=None,ge=0)
        notify: bool = False
        alert_mode: Literal['repo_risk'] | None = None

    @app.post('/api/start')
    def start(body: Source):
        if (body.video is None) == (body.camera is None): raise HTTPException(400,'Chọn một nguồn')
        try: monitor.start(body.video if body.video is not None else body.camera, body.notify)
        except ValueError as e: raise HTTPException(400,str(e))
        return {'started':True}

    @app.post('/api/start-upload')
    async def start_upload(request: Request, notify: bool = False):
        if request.headers.get('content-type') != 'application/octet-stream':
            raise HTTPException(415, 'Hãy chọn tệp video để tải lên')
        name = PureWindowsPath(unquote(request.headers.get('x-video-name', ''))).name
        suffix = PureWindowsPath(name).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            raise HTTPException(400, 'Chọn tệp MP4 hoặc AVI')
        with monitor.lock:
            if monitor.worker and monitor.worker.is_alive():
                raise HTTPException(409, 'Dừng phiên hiện tại trước khi đổi nguồn')

        upload_dir = None
        running = False
        try:
            cache = ROOT / '.cache'
            cache.mkdir(exist_ok=True)
            upload_dir = TemporaryDirectory(prefix='video-upload-', dir=cache)
            video = Path(upload_dir.name) / f'video{suffix}'
            async with await anyio.open_file(video, 'wb') as stream:
                async for chunk in request.stream():
                    await stream.write(chunk)
            if video.stat().st_size == 0:
                raise HTTPException(400, 'Tệp video trống')
            monitor.start(str(video), notify, display_name=name, cleanup=upload_dir.cleanup)
            running = True
        except ClientDisconnect:
            return Response(status_code=400)
        except ValueError as error:
            raise HTTPException(409, str(error)) from error
        except OSError as error:
            raise HTTPException(507, 'Không thể lưu tệp video tạm trên máy') from error
        finally:
            if upload_dir is not None and not running:
                upload_dir.cleanup()
        return {'started': True}

    @app.post('/api/stop')
    def stop(): monitor.stop.set(); return {'stopping':True}

    @app.get('/api/events')
    def events(): return monitor.store.events()

    @app.get('/api/sessions')
    def sessions(): return monitor.store.sessions()

    @app.get('/api/settings/notifications')
    def notification_settings():
        return {'channels': monitor.notification_preferences(), 'telegram_configured': telegram_configured(),
                'last_test': monitor.store.setting('telegram_test')}

    class NotificationPreferences(BaseModel):
        bell: bool
        telegram: bool

    @app.put('/api/settings/notifications')
    def save_notification_settings(body: NotificationPreferences):
        monitor.store.save_setting('notifications', body.model_dump())
        return notification_settings()

    @app.post('/api/settings/bell/test')
    def test_bell():
        return {'status': play_alert_sound()}

    @app.post('/api/settings/telegram/test')
    def test_telegram():
        if not telegram_configured():
            raise HTTPException(409, 'Thiếu cấu hình Telegram. Hãy kiểm tra token và chat ID trên máy.')
        if not monitor.telegram_test_lock.acquire(blocking=False):
            raise HTTPException(409, 'Đang gửi tin thử. Vui lòng chờ kết quả.')
        try:
            try:
                status = send_telegram_text('FallGuard · Tin nhắn kiểm tra kết nối Telegram.')
            except Exception as error:
                status = 'failed:' + type(error).__name__
            result = {'status': status, 'recorded_utc': datetime.now(timezone.utc).isoformat()}
            monitor.store.save_setting('telegram_test', result)
            return result
        finally:
            monitor.telegram_test_lock.release()

    @app.get('/api/profiles')
    def profiles(): return monitor.store.profiles()

    class Profile(BaseModel):
        name: str = Field(min_length=1,max_length=120)

    @app.post('/api/profiles')
    def profile(body: Profile):
        try: return {'id':monitor.store.add_profile(body.name)}
        except ValueError as e: raise HTTPException(400,str(e))

    class GaitStart(BaseModel):
        profile: int
        person: int

    @app.post('/api/gait/start')
    def gait_start(body: GaitStart):
        with monitor.lock:
            if monitor.gait: raise HTTPException(409,'Lượt đo đang chạy')
            if body.profile not in [p['id'] for p in monitor.store.profiles()]: raise HTTPException(400,'Hồ sơ không tồn tại')
            if (body.person not in [p['person'] for p in monitor.people if not p.get('followup_only')]
                    or not monitor.worker or not monitor.worker.is_alive()):
                raise HTTPException(400,'Chọn người đang được theo dõi')
            monitor.gait = GaitSession(body.profile, body.person, monitor.t)
        return {'started':True}

    @app.post('/api/gait/stop')
    def gait_stop():
        with monitor.lock:
            try: return monitor.finish_gait()
            except ValueError as e: raise HTTPException(400,str(e))

    @app.get('/api/gait')
    def gait(): return monitor.store.gait()

    @app.get('/api/models')
    def models():
        reports = {}
        main = Path('checkpoints/official-20-epochs/main')
        for key,path in [('transformer','checkpoints/benchmark/report.json'),
                         ('transformer_main', main/'report.json'),
                         ('risk','checkpoints/risk/report.json')]:
            p = ROOT/path
            reports[key] = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'status':'Chưa train'}
        parity = ROOT/main/'best.onnx.parity.json'
        if parity.exists() and (ROOT/main/'best.onnx').exists():
            reports['transformer_main']['onnx_parity'] = json.loads(parity.read_text(encoding='utf-8'))
        return {'active_checkpoint':monitor.cfg['checkpoint_source'],'reports':reports}
    return app


app = create_app()
