"""Install the pinned reference runtime and apply FallGuard's tracking fix."""

from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'reference' / 'Project-monitoring-model'
UPSTREAM = 'https://github.com/QuocCuong66/Project-monitoring-model.git'
REVISION = '24b4361f759c73be9764a407306a5d6530162e96'
PATCH = ROOT / 'third_party' / 'reference-tracking.patch'


def main():
    if not REFERENCE.exists():
        REFERENCE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'clone', '--no-checkout', UPSTREAM, str(REFERENCE)], check=True)
        subprocess.run(['git', '-C', str(REFERENCE), 'checkout', '--detach', REVISION], check=True)
    git = ['git', '-C', str(REFERENCE)]
    head = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
    if head != REVISION:
        raise SystemExit(f'Expected reference revision {REVISION}, found {head}. Use a clean reference checkout.')

    reverse = subprocess.run([*git, 'apply', '--reverse', '--check', str(PATCH)], capture_output=True)
    if reverse.returncode != 0:
        subprocess.run([*git, 'apply', '--check', str(PATCH)], check=True)
        subprocess.run([*git, 'apply', str(PATCH)], check=True)
    print(f'Reference runtime ready at {REFERENCE}')


if __name__ == '__main__':
    main()
