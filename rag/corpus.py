import hashlib
import re
from pathlib import Path
from urllib.request import Request, urlopen
from .config import DOCS, ROOT

VERSION = 'v3.12.10'
BASE = f'https://raw.githubusercontent.com/python/cpython/{VERSION}/'
CHAPTERS = ('controlflow', 'datastructures', 'inputoutput', 'errors')
MANIFEST = 'corpus_manifest.md'
QUESTION = 'What is the exact corpus verification reference assigned to this RAG Intern document collection?'


def fetch(url):
    request = Request(url, headers={'User-Agent': 'RAG-Intern-Educational-Project'})
    with urlopen(request, timeout=60) as response:
        return response.read()


def prepare():
    DOCS.mkdir(parents=True, exist_ok=True)
    payloads = {}
    for name in CHAPTERS:
        url = BASE + f'Doc/tutorial/{name}.rst'
        print(f'Downloading {url}', flush=True)
        data = fetch(url)
        if len(data) < 1000 or b'<html' in data[:200].lower():
            raise ValueError(f'Unexpected document content: {name}')
        payloads[f'{name}.rst'] = data
    license_data = fetch(BASE + 'LICENSE')
    words = sum(len(v.decode('utf-8').split()) for v in payloads.values())
    if words < 4500:
        raise ValueError(f'Corpus too small: {words} words; need at least 4500.')
    digest = hashlib.sha256()
    entries = []
    for name, data in sorted(payloads.items()):
        digest.update(name.encode('utf-8') + b'\0' + data)
        entries.append(f'- {name}: SHA-256 `{hashlib.sha256(data).hexdigest()}`')
        (DOCS / name).write_bytes(data)
    reference = 'RAG-' + digest.hexdigest()[:16].upper()
    (ROOT / 'data' / 'LICENSE-PYTHON.txt').write_bytes(license_data)
    urls = '\n'.join(f'- {BASE}Doc/tutorial/{name}.rst' for name in CHAPTERS)
    manifest = f'''# RAG Intern corpus verification manifest

This project-specific manifest records the actual downloaded Python documentation files. It is generated locally by the preparation command, not part of the upstream Python documentation.

The exact corpus verification reference assigned to this RAG Intern document collection is **{reference}**.
This reference is derived from the SHA-256 digest of the four downloaded source files and their filenames. It is a reproducible project evidence identifier, not a password or an API key.

Upstream version: {VERSION}. Source word count: {words}. Estimated pages at 300 words per page: {words / 300:.1f} (not a physical PDF page count).

## File integrity
{chr(10).join(entries)}

## Original sources
{urls}

License: see data/LICENSE-PYTHON.txt. Python documentation is distributed under the Python Software Foundation license; upstream notices are retained.
'''
    (DOCS / MANIFEST).write_text(manifest, encoding='utf-8')
    print(f'Prepared {len(payloads)} real chapters plus manifest; {words} words (~{words / 300:.1f} pages).')
    print('Next: python -m rag.cli ingest')


def expected_reference():
    path = DOCS / MANIFEST
    if not path.exists():
        raise ValueError('Run python -m rag.cli prepare first.')
    match = re.search(r'\bRAG-[A-F0-9]{16}\b', path.read_text(encoding='utf-8'))
    if not match:
        raise ValueError('Corpus manifest is missing its verification reference.')
    return match.group()
