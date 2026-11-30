import json
from email import policy
from email.parser import BytesParser
from types import SimpleNamespace

import cv2
import httpx
import numpy as np

import fallguard.notifications as notifications
from fallguard.storage import Store
from fallguard.notifications import Dispatcher, send_telegram_text


def test_windows_alert_plays_three_tones_and_records_delivery(monkeypatch, tmp_path):
    tones = []
    monkeypatch.setattr(notifications.sys, 'platform', 'win32')
    monkeypatch.setitem(notifications.sys.modules, 'winsound', SimpleNamespace(Beep=lambda *tone: tones.append(tone)))
    monkeypatch.setattr(notifications.time, 'sleep', lambda _seconds: None)
    store = Store(tmp_path / 'test.sqlite')
    dispatcher = Dispatcher(store)
    dispatcher.emit({'id': 'one'})
    dispatcher.close()
    assert tones == [(660, 140), (880, 140), (1100, 300)]
    assert store.events()[0]['bell'] == 'played'


def test_network_failure_persists_once_without_token_leak(tmp_path):
    store=Store(tmp_path/'test.sqlite')
    calls=[]
    def fail(event):
        calls.append(event)
        raise ConnectionError('secret-token-must-not-appear')
    dispatcher=Dispatcher(store,bell=False,telegram=True,sender=fail)
    event={'id':'one','person':1,'suspected_at':0,'confirmed_at':16}
    dispatcher.emit(event);dispatcher.emit(event);dispatcher.close()
    rows=store.events()
    assert len(rows)==len(calls)==1
    assert rows[0]['telegram']=='failed:ConnectionError'
    assert 'secret-token' not in str(rows)


def test_no_telegram_configuration(monkeypatch,tmp_path):
    monkeypatch.delenv('TELEGRAM_BOT_TOKEN',raising=False)
    monkeypatch.delenv('TELEGRAM_CHAT_ID',raising=False)
    store=Store(tmp_path/'test.sqlite')
    d=Dispatcher(store,bell=False,telegram=True)
    d.emit({'id':'one'});d.close()
    assert store.events()[0]['telegram']=='not_configured'


def test_telegram_bot_api_records_only_categorized_http_failure(monkeypatch):
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN', 'fake-token')
    monkeypatch.setenv('TELEGRAM_CHAT_ID', '1234')
    client_type = httpx.Client

    def respond(request):
        assert request.url.host == 'api.telegram.org'
        assert request.url.path == '/botfake-token/sendMessage'
        assert json.loads(request.content) == {'chat_id': '1234', 'text': 'Tin thử'}
        return httpx.Response(403, json={'ok': False, 'description': 'private details'})

    monkeypatch.setattr(httpx, 'Client', lambda **kw: client_type(transport=httpx.MockTransport(respond), **kw))
    assert send_telegram_text('Tin thử') == 'failed:http_403'


def test_alert_sends_jpeg_and_caption_without_persisting_image(monkeypatch, tmp_path):
    monkeypatch.setenv('TELEGRAM_BOT_TOKEN', 'fake-token')
    monkeypatch.setenv('TELEGRAM_CHAT_ID', '1234')
    client_type = httpx.Client
    requests = []

    def respond(request):
        requests.append(request.url.path)
        header = f'Content-Type: {request.headers["content-type"]}\r\n\r\n'.encode()
        multipart = BytesParser(policy=policy.default).parsebytes(header + request.content)
        parts = {part.get_param('name', header='content-disposition'): part for part in multipart.iter_parts()}
        assert parts['chat_id'].get_payload(decode=True) == b'1234'
        assert 'ID trong phiên: #7' in parts['caption'].get_payload(decode=True).decode()
        assert parts['photo'].get_content_type() == 'image/jpeg'
        pixels = np.frombuffer(parts['photo'].get_payload(decode=True), dtype=np.uint8)
        assert cv2.imdecode(pixels, cv2.IMREAD_COLOR).shape == (32, 48, 3)
        return httpx.Response(200, json={'ok': True})

    monkeypatch.setattr(httpx, 'Client', lambda **kw: client_type(transport=httpx.MockTransport(respond), **kw))
    store = Store(tmp_path / 'test.sqlite')
    dispatcher = Dispatcher(store, bell=False, telegram=True)
    event = {'id': 'one', 'person': 7, 'alert_mode': 'repo_risk'}
    dispatcher.emit(event, snapshot=np.zeros((32, 48, 3), dtype=np.uint8))
    dispatcher.emit(event, snapshot=np.zeros((32, 48, 3), dtype=np.uint8))
    dispatcher.close()
    assert requests == ['/botfake-token/sendPhoto']
    assert store.events() == [dict(event, bell='disabled', telegram='sent')]


def test_photo_rejection_falls_back_to_alert_text(monkeypatch, tmp_path):
    monkeypatch.setattr(notifications, 'send_telegram_photo', lambda _message, _snapshot: 'failed:http_400')
    messages = []

    def send_text(message):
        messages.append(message)
        return 'sent'

    monkeypatch.setattr(notifications, 'send_telegram_text', send_text)
    store = Store(tmp_path / 'test.sqlite')
    dispatcher = Dispatcher(store, bell=False, telegram=True)
    dispatcher.emit({'id': 'one', 'person': 7}, snapshot=np.zeros((4, 4, 3), dtype=np.uint8))
    dispatcher.close()
    assert len(messages) == 1 and '#7' in messages[0]
    assert store.events()[0]['telegram'] == 'sent_text_only'
