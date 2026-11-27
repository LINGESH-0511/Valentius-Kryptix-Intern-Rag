# Document dataset

Run `python -m rag.cli prepare` to download four complete chapters of the official Python 3.12.10 tutorial into `docs/`. The command checks that the combined word count is at least 4,500, writes a reproducible corpus verification manifest and downloads the upstream license. The originals remain unmodified. See the generated manifest for source URLs and SHA-256 hashes.

You can also add text-based PDF, Markdown, RST or TXT documents here. Scanned PDFs require OCR, which this project does not implement. Re-run ingestion after changes. Only upload documents that you may redistribute; retrieved passages are sent to the configured API when generation is enabled.
