"""Measured hardware inventory. Training never silently falls back to CPU."""
import argparse
import importlib.metadata
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil
from .common import save_json


def inspect(paths=('.',)):
    result = {'measured_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'platform': platform.platform(), 'processor': platform.processor(),
              'python': sys.version, 'executable': sys.executable,
              'ram_total_bytes': psutil.virtual_memory().total,
              'ram_available_bytes': psutil.virtual_memory().available, 'disks': {}, 'packages': {}}
    for path in paths:
        p = Path(path).resolve()
        while not p.exists():
            p = p.parent
        result['disks'][str(p)] = shutil.disk_usage(p)._asdict()
    try:
        p = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.used',
                            '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
        result['nvidia_smi'] = p.stdout.strip() if p.returncode == 0 else p.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        result['nvidia_smi'] = type(e).__name__
    for name in ['torch', 'onnxruntime', 'onnxruntime-directml', 'numpy', 'opencv-contrib-python', 'scikit-learn']:
        try:
            result['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result['packages'][name] = None
    try:
        import torch
        result['torch_cuda'] = {'available': torch.cuda.is_available(), 'build': torch.version.cuda,
                                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
        if torch.cuda.is_available():
            x = torch.ones((32, 32), device='cuda')
            (x @ x).sum().item()
            torch.cuda.synchronize()
            result['torch_cuda']['compute_probe'] = 'passed'
    except (ImportError, RuntimeError, OSError) as e:
        result['torch_cuda'] = {'available': False, 'reason': str(e)}
    try:
        import onnxruntime as ort
        result['ort_providers'] = ort.get_available_providers()
    except ImportError:
        result['ort_providers'] = []
    return result


def require_cuda(expected='RTX 4060'):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(f'CUDA unavailable: torch={torch.__version__}, CUDA build={torch.version.cuda}. '
                           'Check nvidia-smi and install the CUDA wheel in .venv-train. CPU training was NOT started.')
    name = torch.cuda.get_device_name(0)
    if expected and expected not in name:
        raise RuntimeError(f'Expected {expected}, PyTorch detected {name}. Update expected_gpu explicitly.')
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='reports/hardware.json')
    ap.add_argument('--paths', nargs='+', default=['.', 'C:/'])
    ap.add_argument('--require-cuda', action='store_true')
    args = ap.parse_args()
    report = inspect(args.paths)
    save_json(args.out, report)
    print(__import__('json').dumps(report, indent=2))
    if args.require_cuda:
        require_cuda()


if __name__ == '__main__':
    main()
