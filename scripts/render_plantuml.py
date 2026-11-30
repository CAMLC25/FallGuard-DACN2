"""Render the report diagrams through the official PlantUML server."""

import argparse
import base64
from pathlib import Path
import re
import zlib

import httpx


SERVER = 'https://www.plantuml.com/plantuml/png/'
PLANTUML_ALPHABET = str.maketrans(
    'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/',
    '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_',
)
DIAGRAM = re.compile(r'^@startuml ([a-z0-9-]+)\r?\n(.*?)^@enduml\s*$', re.MULTILINE | re.DOTALL)
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def encode(source):
    compressor = zlib.compressobj(wbits=-15)
    compressed = compressor.compress(source.encode('utf-8')) + compressor.flush()
    padded = compressed + b'\0' * (-len(compressed) % 3)
    return base64.b64encode(padded).decode('ascii').translate(PLANTUML_ALPHABET)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('reports/plantuml/FallGuard.puml'))
    parser.add_argument('--out', type=Path, default=Path('reports/plantuml'))
    args = parser.parse_args()
    diagrams = DIAGRAM.findall(args.source.read_text(encoding='utf-8-sig'))
    if not diagrams or len(dict(diagrams)) != len(diagrams):
        parser.error('Expected one or more uniquely named PlantUML diagrams')

    args.out.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=30, follow_redirects=True, headers={'User-Agent': 'FallGuard documentation generator'}) as client:
        for name, body in diagrams:
            source = f'@startuml\n{body}@enduml\n'
            response = client.get(SERVER + encode(source))
            data = response.content
            if not response.is_success or not data.startswith(PNG_SIGNATURE) or response.headers.get('X-PlantUML-Diagram-Error'):
                parser.error(f'PlantUML could not render {name} (HTTP {response.status_code})')
            file = args.out / (name + '.png')
            file.write_bytes(data)
            print(file, flush=True)


if __name__ == '__main__':
    main()
