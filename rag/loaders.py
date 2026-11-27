from .config import DOCS


def load_documents():
    """Yield (source, page, text). Page 0 indicates a text document."""
    for path in sorted(DOCS.rglob('*')):
        if not path.is_file():
            continue
        source = path.relative_to(DOCS).as_posix()
        if path.suffix.lower() in {'.md', '.txt', '.rst'}:
            text = path.read_text(encoding='utf-8-sig')
            if text.strip():
                yield source, 0, text
        elif path.suffix.lower() == '.pdf':
            from pypdf import PdfReader
            reader = PdfReader(path)
            for page, obj in enumerate(reader.pages, 1):
                text = obj.extract_text() or ''
                if text.strip():
                    yield source, page, text
                else:
                    print(f'Warning: no extractable text in {source}, page {page}.')
