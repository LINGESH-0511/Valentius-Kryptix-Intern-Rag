import hashlib
from functools import lru_cache
from .config import DB, COLLECTION, EMBED_MODEL, CHUNK_SIZE, OVERLAP, TOP_K
from .loaders import load_documents
from .chunking import split_text


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device='cpu')


def client():
    import chromadb
    return chromadb.PersistentClient(path=str(DB))


def ingest():
    documents = list(load_documents())
    if not documents:
        raise ValueError('No documents found. Run prepare or add files to data/docs.')
    model = embedder()
    if model.max_seq_length < CHUNK_SIZE + 2:
        raise ValueError('Embedding model context limit is too small for this chunk size.')
    chunks = [chunk for source, page, text in documents
              for chunk in split_text(text, model.tokenizer, source, page, CHUNK_SIZE, OVERLAP)]
    if not chunks:
        raise ValueError('No valid chunks produced.')
    print(f'Created {len(chunks)} chunks from {len(set(c.source for c in chunks))} documents.')
    for chunk in chunks[:3]:
        print(f'\nSample: {chunk.source}, chunk {chunk.number}, {chunk.tokens} tokens\n{chunk.text}\n')
    # Embed first so an embedding failure does not delete an existing index.
    vectors = model.encode([c.text for c in chunks], normalize_embeddings=True,
                           batch_size=32, show_progress_bar=True).tolist()
    db = client()
    existing = {item if isinstance(item, str) else item.name for item in db.list_collections()}
    if COLLECTION in existing:
        db.delete_collection(COLLECTION)
    col = db.create_collection(name=COLLECTION, embedding_function=None,
                               metadata={'hnsw:space': 'cosine'})
    for start in range(0, len(chunks), 100):
        group = chunks[start:start + 100]
        col.add(ids=[hashlib.sha256(f'{c.source}:{c.page}:{c.number}'.encode()).hexdigest() for c in group],
                documents=[c.text for c in group],
                embeddings=vectors[start:start + 100],
                metadatas=[{'source': c.source, 'page': c.page, 'chunk': c.number,
                            'tokens': c.tokens} for c in group])
    print(f'Indexed {col.count()} chunks in persistent ChromaDB: {DB}')
    return col.count()


def retrieve(question, top_k=TOP_K):
    if not question.strip() or top_k < 1:
        raise ValueError('Provide a nonempty question and a positive top-k.')
    db = client()
    existing = {item if isinstance(item, str) else item.name for item in db.list_collections()}
    if COLLECTION not in existing:
        raise ValueError('Index not found. Run python -m rag.cli ingest first.')
    col = db.get_collection(COLLECTION, embedding_function=None)
    if col.count() == 0:
        raise ValueError('Index is empty. Run ingest again.')
    query = 'Represent this sentence for searching relevant passages: ' + question
    vector = embedder().encode([query], normalize_embeddings=True).tolist()
    results = col.query(query_embeddings=vector, n_results=min(top_k, col.count()),
                        include=['documents', 'metadatas', 'distances'])
    return [{'id': f'S{i}', 'text': text, 'source': meta['source'], 'page': meta['page'],
             'chunk': meta['chunk'], 'tokens': meta['tokens'], 'distance': float(distance)}
            for i, (text, meta, distance) in enumerate(zip(results['documents'][0],
                results['metadatas'][0], results['distances'][0]), 1)]
