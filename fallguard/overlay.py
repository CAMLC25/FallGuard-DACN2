"""Vietnamese labels rendered on the video itself."""

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ACTIONS = {
    'walking': 'Đi bộ', 'standing': 'Đứng', 'sitting': 'Ngồi',
    'lying': 'Nằm', 'bending': 'Cúi người', 'falling': 'Đang ngã',
    'getting_up': 'Đứng dậy', 'stumbling': 'Loạng choạng',
    'abnormal_movement': 'Cử động bất thường', 'immobile': 'Bất động',
    'calibrating': 'Đang thu tư thế', 'safe': 'Rủi ro thấp',
    'chưa đủ dữ liệu': 'Chưa đủ dữ liệu',
}
STATES = {
    'NORMAL': 'Bình thường', 'SUSPICIOUS': 'Nghi ngã',
    'ABNORMAL': 'Bất thường', 'HIGH_RISK': 'Nguy cơ ngã cao',
    'ALERT_SENT': 'Đã xác nhận', 'WAITING_FOR_CONFIRMATION': 'Đang theo dõi cảnh báo',
}


def action_label(action):
    return ACTIONS.get(action.lower(), 'Chưa rõ hành động')


@lru_cache(maxsize=12)
def font(size):
    for name in ('segoeui.ttf', 'arial.ttf', 'DejaVuSans.ttf'):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


@lru_cache(maxsize=256)
def label_image(lines, size, background, foreground):
    face = font(size)
    bounds = [face.getbbox(line) for line in lines]
    width = max(right - left for left, _, right, _ in bounds) + 14
    line_height = size + 6
    image = Image.new('RGB', (width, line_height * len(lines) + 8), background[::-1])
    drawing = ImageDraw.Draw(image)
    for index, (line, (left, top, _, _)) in enumerate(zip(lines, bounds)):
        drawing.text((7 - left, 4 + index * line_height - top), line, font=face, fill=foreground[::-1])
    return np.asarray(image)[:, :, ::-1].copy()


def draw_label(frame, lines, x=8, y=8, *, right=False, above=False,
               background=(28, 36, 43), foreground=(255, 255, 255)):
    height, width = frame.shape[:2]
    size = max(12, min(27, round(width / 43)))
    tile = label_image(tuple(lines), size, background, foreground)[:height, :width]
    tile_height, tile_width = tile.shape[:2]
    left = max(0, min(x - tile_width if right else x, width - tile_width))
    top = max(0, min(y - tile_height if above else y, height - tile_height))
    frame[top:top + tile_height, left:left + tile_width] = tile


class VietnameseOverlay:
    def __init__(self, visualizer):
        self.show_skeleton = visualizer.show_skeleton
        self.draw_skeleton = visualizer.draw_skeleton
        self.get_state_color = visualizer.get_state_color

    def draw_person_card(self, frame, track_id, bbox, state, action, risk_score, evidence=None):
        evidence = evidence or {}
        state = evidence.get('fall_state', state)
        action = evidence.get('primary_action', action)
        risk_score = evidence.get('fall_risk', risk_score)
        x1, y1, x2, y2 = map(int, bbox)
        color = self.get_state_color(state)
        is_alert = state in ('HIGH_RISK', 'ALERT_SENT', 'WAITING_FOR_CONFIRMATION')
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if is_alert or risk_score >= .7 else 2, cv2.LINE_AA)
        state_label = STATES.get(state, 'Đang theo dõi')
        position = max(y1, 82)
        draw_label(frame, (f'#{track_id} · {action_label(action)} · {state_label}',), x1, position, above=True)
        if state in ('HIGH_RISK', 'ALERT_SENT'):
            title = 'Cảnh báo té ngã' if state == 'ALERT_SENT' else 'Nguy cơ ngã cao'
            draw_label(frame, (f'{title} · Người #{track_id}', 'Vui lòng kiểm tra người được giám sát'),
                       8, frame.shape[0] - 8, above=True, background=(22, 23, 150))
        return frame

    def draw_hud(self, frame, fps, active_tracks, system_status='ONLINE', telemetry=None):
        telemetry = telemetry or {}
        if telemetry.get('ai_bypassed'):
            lines = ('Tạm ngưng quét', 'Ít chuyển động')
        elif telemetry.get('tier0_status') == 'RISK_SCAN':
            lines = ('Tiếp tục quét', 'Đang kiểm tra nguy cơ ngã')
        else:
            lines = ('Đang quét', f'Số người theo dõi: {active_tracks}')
        draw_label(frame, lines, frame.shape[1] - 8, 8, right=True)
        return frame
