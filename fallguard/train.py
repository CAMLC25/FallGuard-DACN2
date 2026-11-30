"""Real-data CUDA training with one-epoch benchmark and explicit main-run gate."""
import argparse
import json
import random
import threading
import time
from pathlib import Path
import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import confusion_matrix, f1_score
from .common import CLASSES, config, save_json, sha256
from .features import normalize_window
from .hardware import require_cuda, inspect
from .model import Transformer


class Windows(Dataset):
    def __init__(self, folder, split, augment=False, seed=42):
        self.x = np.load(Path(folder)/'x.npy', mmap_mode='r')
        self.y = np.load(Path(folder)/'y.npy', mmap_mode='r')
        sp = np.load(Path(folder)/'split.npy', mmap_mode='r')
        self.indices = np.flatnonzero(sp == split)
        self.augment, self.rng = augment, np.random.default_rng(seed)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        raw = np.array(self.x[i], dtype=np.float32)
        if self.augment:
            angle = self.rng.uniform(-.25, .25)
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            raw[..., :2] = raw[..., :2] @ rotation.T
        return torch.from_numpy(normalize_window(raw)), int(self.y[i])


class MemoryMeter:
    def __init__(self):
        self.stop = threading.Event()
        self.peak_rss = 0
        self.min_available = psutil.virtual_memory().available
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            self.peak_rss = max(self.peak_rss, psutil.Process().memory_info().rss)
            self.min_available = min(self.min_available, psutil.virtual_memory().available)
            self.stop.wait(.1)


def evaluate(model, loader, device):
    truth, pred = [], []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
            truth.extend(y.tolist())
    return {'macro_f1': float(f1_score(truth, pred, labels=list(range(10)), average='macro', zero_division=0)),
            'confusion': confusion_matrix(truth, pred, labels=list(range(10))).tolist(), 'samples': len(truth)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/train.json')
    ap.add_argument('--data')
    ap.add_argument('--checkpoint-dir')
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--benchmark', action='store_true')
    ap.add_argument('--benchmark-report')
    ap.add_argument('--export', action='store_true')
    args = ap.parse_args()
    cfg = config(args.config)
    if cfg['device'] != 'cuda':
        raise ValueError('This Transformer training profile requires CUDA; CPU fallback is disabled')
    gpu = require_cuda(cfg['expected_gpu'])
    data = Path(args.data or Path(cfg['dataset_dir'])/'windows')
    manifest_path = data/'manifest.json'
    if not manifest_path.exists():
        raise FileNotFoundError(f'Required {manifest_path}; run python -m fallguard.prepare first')
    manifest = json.loads(manifest_path.read_text())
    if manifest['classes'] != CLASSES or manifest['sample_hz'] != 15 or manifest['window'] != 30:
        raise ValueError('Dataset contract mismatch')
    epochs = 1 if args.benchmark else (args.epochs or cfg['epochs'])
    if epochs < 1 or cfg['batch_size'] < 1 or cfg['num_workers'] != 0:
        raise ValueError('Use positive epochs/batch size and num_workers=0 for this Windows profile')
    if epochs > 1:
        if not args.benchmark_report:
            raise ValueError('Run --benchmark first and pass --benchmark-report before a long run')
        prior = json.loads(Path(args.benchmark_report).read_text())
        if prior['dataset_manifest_sha256'] != sha256(manifest_path) or prior['batch_size'] != cfg['batch_size'] or prior['gpu'] != gpu:
            raise ValueError('Benchmark does not match dataset/batch/GPU')
    seed = cfg['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    train, val = Windows(data, 0, True, seed), Windows(data, 1)
    subjects = np.load(data/'subject.npy')
    if set(subjects[train.indices]) & set(subjects[val.indices]):
        raise ValueError('Participant leakage')
    if len(train) == 0 or len(val) == 0:
        raise ValueError('Empty train or validation split')
    loaders = [DataLoader(d, batch_size=cfg['batch_size'], shuffle=i == 0, num_workers=0, drop_last=False)
               for i, d in enumerate((train, val))]
    out = Path(args.checkpoint_dir or cfg['checkpoint_dir']) / ('benchmark' if args.benchmark else 'main')
    out.mkdir(parents=True, exist_ok=True)
    if (out/'best.pt').exists():
        raise FileExistsError(f'{out}/best.pt exists; choose a new checkpoint directory')
    model = Transformer().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=.05)
    counts = np.bincount(train.y[train.indices], minlength=10)
    weights = np.sqrt(counts.sum()/np.maximum(counts, 1)/10)
    weights[counts == 0] = 0
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device='cuda'), label_smoothing=.1)
    meter = MemoryMeter(); meter.thread.start()
    torch.cuda.reset_peak_memory_stats()
    started, best, history = time.perf_counter(), -1, []
    try:
        for epoch in range(epochs):
            torch.cuda.synchronize(); tick = time.perf_counter()
            model.train(); samples, total = 0, 0
            for x, y in loaders[0]:
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(x.cuda()), y.cuda())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                samples += len(y); total += loss.item()*len(y)
            torch.cuda.synchronize(); train_seconds = time.perf_counter()-tick
            metrics = evaluate(model, loaders[1], 'cuda')
            torch.cuda.synchronize()
            row = {'epoch': epoch+1, 'train_samples': samples, 'train_seconds': train_seconds,
                   'epoch_seconds': time.perf_counter()-tick, 'loss': total/samples, **metrics}
            history.append(row); print(json.dumps(row), flush=True)
            if metrics['macro_f1'] > best:
                best = metrics['macro_f1']
                torch.save({'model_state_dict': model.state_dict(), 'classes': CLASSES,
                            'config': cfg, 'metrics': metrics, 'seed': seed}, out/'best.pt')
    finally:
        meter.stop.set(); meter.thread.join()
    report = {'gpu': gpu, 'hardware': inspect([data, out]), 'batch_size': cfg['batch_size'], 'num_workers': 0,
              'dataset_manifest_sha256': sha256(manifest_path), 'config': cfg, 'history': history,
              'elapsed_seconds': time.perf_counter()-started, 'peak_process_ram_bytes': meter.peak_rss,
              'min_system_available_ram_bytes': meter.min_available,
              'peak_vram_allocated_bytes': torch.cuda.max_memory_allocated(),
              'peak_vram_reserved_bytes': torch.cuda.max_memory_reserved(),
              'vram_scope': 'PyTorch allocator only; hardware.nvidia_smi is a snapshot of whole GPU',
              'checkpoint': str(out/'best.pt'), 'mode': 'one_epoch_benchmark' if args.benchmark else 'training',
              'recommendation': f'Keep batch_size={cfg["batch_size"]},num_workers=0; validate more epochs before deploying.',
              'validation_warning': 'Selection split, not independent test; lying/immobile are weak derived labels.'}
    save_json(out/'report.json', report)
    if args.export:
        export(out/'best.pt', out/'best.onnx', loaders[1])


def export(checkpoint, destination, loader):
    import onnxruntime as ort
    model = Transformer().eval()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict'])
    # Avoid fused native Transformer path in the legacy ONNX exporter.
    torch.backends.mha.set_fastpath_enabled(False)
    sample = next(iter(loader))[0][:1]
    torch.onnx.export(model, sample, str(destination), input_names=['skeletal_sequence'], output_names=['action_logits'],
                      opset_version=17, dynamo=False, dynamic_axes={'skeletal_sequence': {0: 'batch'}, 'action_logits': {0: 'batch'}})
    with torch.no_grad():
        expected = model(sample).numpy()
    actual = ort.InferenceSession(str(destination), providers=['CPUExecutionProvider']).run(None, {'skeletal_sequence': sample.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    save_json(str(destination)+'.parity.json', {'max_abs_error': float(np.abs(actual-expected).max()),
               'sample': 'first real validation window', 'passed': True, 'classes': CLASSES})


if __name__ == '__main__':
    main()
