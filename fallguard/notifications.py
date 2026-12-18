"""Persist first; deliver asynchronously; never log tokens or exception URLs."""
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time
import cv2
from dotenv import load_dotenv
import httpx
from .common import ROOT


load_dotenv(ROOT / '.env')


def telegram_configured():
    return all(os.getenv(key, '').strip() for key in ('TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID'))


def _telegram_request(method, content, *, files=None):
    token = os.getenv('TELEGRAM_BOT_TOKEN', '').strip()
    chat = os.getenv('TELEGRAM_CHAT_ID', '').strip()
    if not token or not chat:
        return 'not_configured'
    payload = {'chat_id': chat, **content}
    request = {'data': payload, 'files': files} if files else {'json': payload}
    with httpx.Client(timeout=8) as client:
        response = client.post(f'https://api.telegram.org/bot{token}/{method}', **request)
        if not response.is_success:
            return f'failed:http_{response.status_code}'
        return 'sent' if response.json().get('ok') is True else 'failed:api'


def send_telegram_text(message):
    return _telegram_request('sendMessage', {'text': message})


def send_telegram_photo(message, snapshot):
    try:
        encoded, jpeg = cv2.imencode('.jpg', snapshot, [cv2.IMWRITE_JPEG_QUALITY, 85])
    except cv2.error:
        return 'failed:encoding'
    if not encoded:
        return 'failed:encoding'
    return _telegram_request('sendPhoto', {'caption': message},
                             files={'photo': ('fallguard-alert.jpg', jpeg.tobytes(), 'image/jpeg')})


def play_alert_sound():
    if sys.platform != 'win32':
        return 'unavailable'
    try:
        import winsound
        winsound.Beep(660, 140)
        time.sleep(.08)
        winsound.Beep(880, 140)
        time.sleep(.08)
        winsound.Beep(1100, 300)
        return 'played'
    except (ImportError, RuntimeError, OSError):
        return 'failed'


class Dispatcher:
    def __init__(self, store, bell=True, telegram=False, sender=None):
        self.store, self.bell, self.telegram = store, bell, telegram
        self.sender = sender
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='alerts')

    def emit(self, event, *, snapshot=None):
        if self.store.event(event):
            self.pool.submit(self.deliver, event, snapshot if self.telegram else None)

    def update_followup(self, event_id, followup):
        reminder = self.store.update_followup(
            event_id, followup,
            queue_reminder=(self.telegram and followup['state'] == 'immobile'
                            and followup['milestone_at_seconds'] is not None),
        )
        if reminder is not None:
            self.pool.submit(self.deliver_followup, reminder)

    def deliver_followup(self, event):
        message = (f'Nhắc lại cảnh báo té ngã. Người #{event["person"]} vẫn nằm bất động '
                   f'hơn 15 giây sau cảnh báo. Vui lòng kiểm tra ngay.\nMã sự kiện: {event["id"]}')
        try:
            status = (self.sender(dict(event, notification_kind='immobility_followup'))
                      if self.sender else send_telegram_text(message))
        except Exception as e:
            status = 'failed:' + type(e).__name__
        self.store.followup_delivery(event['id'], status)

    def deliver(self, event, snapshot=None):
        bell = play_alert_sound() if self.bell else 'disabled'
        self.store.delivery(event['id'], 'bell', bell)
        status = 'disabled'
        if self.telegram:
            try:
                status = self.sender(event) if self.sender else self.send_telegram(event, snapshot)
            except Exception as e:
                status = 'failed:' + type(e).__name__
        self.store.delivery(event['id'], 'telegram', status)

    @staticmethod
    def send_telegram(event, snapshot=None):
        message = ('Có dấu hiệu té ngã. Vui lòng kiểm tra người được giám sát.'
                   if event.get('alert_mode') == 'repo_risk'
                   else 'Nghi té ngã, nằm bất động trên 15 giây. Vui lòng kiểm tra người được giám sát.')
        if event.get('person') is not None:
            message += f'\nID trong phiên: #{event["person"]}'
        if event.get('recorded_utc'):
            message += f'\nGiờ ghi nhận (UTC): {event["recorded_utc"][:19].replace("T", " ")}'
        if event.get('risk_score') is not None:
            message += f'\nĐiểm rủi ro: {event["risk_score"]:.2f}'
        if snapshot is not None:
            status = send_telegram_photo(message, snapshot)
            if not status.startswith('failed:'):
                return status
            status = send_telegram_text(message)
            return 'sent_text_only' if status == 'sent' else status
        return send_telegram_text(message)

    def close(self):
        self.pool.shutdown(wait=True)
