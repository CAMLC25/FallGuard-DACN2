"""ONNX-only inference; no PyTorch import or random-weight fallback."""
import cv2
import numpy as np
import onnxruntime as ort
from .features import normalize_window
from .common import CLASSES


def session(path, provider, device_id=None):
    available = ort.get_available_providers()
    providers = ['CPUExecutionProvider']
    if provider == 'directml' and 'DmlExecutionProvider' in available:
        opts = {'device_id': str(device_id)} if device_id is not None else {'performance_preference': 'high_performance', 'device_filter': 'gpu'}
        providers.insert(0, ('DmlExecutionProvider', opts))
    elif provider == 'cuda' and 'CUDAExecutionProvider' in available:
        providers.insert(0, 'CUDAExecutionProvider')
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_mem_pattern = False if provider == 'directml' else True
    options.intra_op_num_threads = 2
    options.add_free_dimension_override_by_name('batch', 1)
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


class Models:
    def __init__(self, cfg):
        self.pose = session(cfg['pose_model'], cfg.get('pose_provider', cfg['provider']), cfg.get('dml_device_id'))
        self.action = session(cfg['action_model'], cfg.get('action_provider', cfg['provider']), cfg.get('dml_device_id'))
        self.threshold = cfg['detection_confidence']
        if self.action.get_inputs()[0].shape[1:] != [30, 17, 3]:
            raise ValueError('Action model must accept (batch,30,17,3)')
        if self.action.get_outputs()[0].shape[-1] != len(CLASSES):
            raise ValueError('Action class count does not match contract')

    def detect(self, frame):
        boxes, poses, _ = self.detect_with_scores(frame, self.threshold)
        return boxes, poses

    def detect_with_scores(self, frame, threshold):
        h, w = frame.shape[:2]
        ratio = min(640/w, 640/h)
        rw, rh = round(w*ratio), round(h*ratio)
        left, top = round((640-rw)/2-.1), round((640-rh)/2-.1)
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[top:top+rh, left:left+rw] = cv2.resize(frame, (rw, rh))
        tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32)  # BGR 0..255, no RGB conversion
        dets, keypoints = self.pose.run(None, {self.pose.get_inputs()[0].name: tensor})[:2]
        keep = dets[0, :, 4] >= threshold
        boxes, poses = dets[0, keep, :4].copy(), keypoints[0, keep].copy()
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]]-left)/ratio, 0, w)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]]-top)/ratio, 0, h)
        poses[..., 0] = np.clip((poses[..., 0]-left)/ratio, 0, w)
        poses[..., 1] = np.clip((poses[..., 1]-top)/ratio, 0, h)
        return boxes, poses, dets[0, keep, 4]

    def classify(self, poses):
        x = normalize_window(poses)[None]
        logits = self.action.run(None, {self.action.get_inputs()[0].name: x})[0][0]
        p = np.exp(logits-logits.max())
        p /= p.sum()
        return CLASSES[int(p.argmax())], p
