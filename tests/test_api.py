from pathlib import Path
from threading import Event
from urllib.parse import quote

from fastapi.testclient import TestClient
import fallguard.app as dashboard
from fallguard.app import create_app
from fallguard.storage import Store


def test_dashboard_profiles_and_missing_source(tmp_path):
    app=create_app(); app.state.monitor.store=Store(tmp_path/'app.sqlite')
    with TestClient(app) as client:
        page = client.get('/')
        assert page.status_code == 200
        assert 'id="alert-mode"' not in page.text
        assert client.get('/health').json()=={'ok':True}
        assert client.post('/api/start',json={}).status_code==400
        assert client.post('/api/start',json={'video':'missing.mp4'}).status_code==400
        assert client.post('/api/profiles',json={'name':'Người thử nghiệm'}).status_code==200
        assert len(client.get('/api/profiles').json())==1
        assert client.post('/api/gait/start',json={'profile':1,'person':999}).status_code==400
        assert client.post('/api/gait/stop').status_code==400
        models = client.get('/api/models').json()
        assert models['active_checkpoint']
        assert 'transformer_main' in models['reports']
        assert client.get('/api/status').json()['alert_mode'] == 'repo_risk'
        assert client.post('/api/start', json={'camera': 0, 'alert_mode': 'invalid'}).status_code == 422
        assert client.post('/api/start', json={'camera': 0, 'alert_mode': 'immobile_15s'}).status_code == 422
        assert client.post('/api/stop',json={},headers={'Origin':'https://other.example'}).status_code==403


def test_dashboard_lists_only_available_demo_videos(monkeypatch, tmp_path):
    app = create_app()
    app.state.monitor.store = Store(tmp_path / 'events.sqlite')
    monkeypatch.setattr(dashboard, 'DEMO_VIDEOS', (
        ('sample.mp4', 'Té ngã', 'Kiểm tra lịch sử cảnh báo'),
        ('absent.mp4', 'Thiếu tệp', ''),
    ))
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    with TestClient(app) as client:
        assert client.get('/api/demo-videos').json() == []
        (tmp_path / 'sample.mp4').touch()
        assert client.get('/api/demo-videos').json() == [
            {'path': 'sample.mp4', 'label': 'Té ngã', 'hint': 'Kiểm tra lịch sử cảnh báo'},
        ]
        assert not client.get('/api/status').json()['active']


def test_dashboard_starts_selected_file_and_removes_temporary_copy(monkeypatch, tmp_path):
    cfg = dashboard.config()
    cfg['database'] = str(tmp_path / 'events.sqlite')
    monkeypatch.setattr(dashboard, 'ROOT', tmp_path)
    monkeypatch.setattr(dashboard, 'config', lambda _path: dict(cfg))
    uploads = []

    def run(source, _cfg, **kwargs):
        path = Path(source)
        uploads.append((path, path.read_bytes(), kwargs['notify']))
        return {'session': 'example', 'frames': 3, 'processing_fps': 23, 'alerts': []}

    monkeypatch.setattr(dashboard, 'run', run)
    app = create_app()
    headers = {'Content-Type': 'application/octet-stream', 'X-Video-Name': quote('C:/video/Đi bộ.AVI')}
    with TestClient(app) as client:
        assert client.post('/api/start-upload', json={}).status_code == 415
        assert client.post('/api/start-upload', content=b'text', headers={**headers, 'X-Video-Name': 'bad.txt'}).status_code == 400
        assert client.post('/api/start-upload', content=b'', headers=headers).status_code == 400
        assert client.post('/api/start-upload?notify=true', content=b'video', headers=headers).json() == {'started': True}
        app.state.monitor.worker.join(timeout=2)
        assert not app.state.monitor.worker.is_alive()
        assert client.get('/api/status').json()['source'] == 'Đi bộ.AVI'
        assert client.get('/api/sessions').json()[0]['source'] == 'Đi bộ.AVI'

    (uploaded, data, notified), = uploads
    assert uploaded.suffix == '.avi' and data == b'video' and notified
    assert list((tmp_path / '.cache').iterdir()) == []


def test_dashboard_runs_repo_risk_with_no_mode_in_request(monkeypatch, tmp_path):
    cfg = dashboard.config()
    cfg.update(database=str(tmp_path / 'demo.sqlite'), alert_mode='immobile_15s')
    monkeypatch.setattr(dashboard, 'config', lambda _path: dict(cfg))
    finished = Event()
    runs = []

    def run(source, settings, **kwargs):
        runs.append((source, settings['alert_mode'], kwargs['notify']))
        finished.set()
        return {'session': 'example', 'frames': 3, 'processing_fps': 23, 'alerts': []}

    monkeypatch.setattr(dashboard, 'run', run)
    with TestClient(create_app()) as client:
        response = client.post('/api/start', json={'camera': 0})
        assert response.json() == {'started': True}
        assert finished.wait(2)
        assert runs == [(0, 'repo_risk', False)]
        status = client.get('/api/status').json()
        assert status['source'] == 0
        assert status['alert_mode'] == 'repo_risk'


def test_notification_settings_and_test_result_survive_restart(monkeypatch, tmp_path):
    cfg = dashboard.config()
    cfg['database'] = str(tmp_path / 'local.sqlite')
    monkeypatch.setattr(dashboard, 'config', lambda _path: dict(cfg))
    monkeypatch.delenv('TELEGRAM_BOT_TOKEN', raising=False)
    monkeypatch.delenv('TELEGRAM_CHAT_ID', raising=False)
    with TestClient(create_app()) as client:
        default = client.get('/api/settings/notifications').json()
        assert not default['telegram_configured']
        assert client.post('/api/settings/telegram/test', json={}).status_code == 409
        saved = client.put('/api/settings/notifications', json={'bell': False, 'telegram': True})
        assert saved.json()['channels'] == {'bell': False, 'telegram': True}

    monkeypatch.setenv('TELEGRAM_BOT_TOKEN', 'private-test-token')
    monkeypatch.setenv('TELEGRAM_CHAT_ID', 'private-test-chat')
    calls = []

    def send(message):
        calls.append(message)
        return 'sent'

    monkeypatch.setattr(dashboard, 'send_telegram_text', send)
    with TestClient(create_app()) as client:
        result = client.post('/api/settings/telegram/test', json={}).json()
        assert result['status'] == 'sent'
        assert len(calls) == 1
        assert client.get('/api/events').json() == []

    with TestClient(create_app()) as client:
        settings = client.get('/api/settings/notifications').json()
        assert settings['channels'] == {'bell': False, 'telegram': True}
        assert settings['telegram_configured'] and settings['last_test'] == result
        assert 'private-test' not in str(settings)


def test_dashboard_can_preview_bell_with_channel_disabled(monkeypatch, tmp_path):
    app = create_app()
    app.state.monitor.store = Store(tmp_path / 'local.sqlite')
    app.state.monitor.store.save_setting('notifications', {'bell': False, 'telegram': False})
    calls = []

    def preview():
        calls.append(True)
        return 'played'

    monkeypatch.setattr(dashboard, 'play_alert_sound', preview)
    with TestClient(app) as client:
        assert 'id="test-bell"' in client.get('/').text
        assert client.post('/api/settings/bell/test', json={}).json() == {'status': 'played'}
        assert calls == [True]
        assert client.get('/api/events').json() == []
