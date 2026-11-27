from datetime import datetime, timezone
from .config import README, LLM_MODEL
from .corpus import QUESTION, MANIFEST, expected_reference
from .store import retrieve
from .llm import generate

START = '<!-- COMPARISON_START -->'
END = '<!-- COMPARISON_END -->'


def retrieval_checks():
    reference = expected_reference()
    checks = [(QUESTION, MANIFEST, reference),
              ('How can I catch and handle exceptions using try and except in Python?', 'errors.rst', 'except'),
              ('What does list.append do in Python?', 'datastructures.rst', 'append')]
    passed = True
    for question, source, keyword in checks:
        hits = retrieve(question)
        ok = any(h['source'] == source and keyword.lower() in h['text'].lower() for h in hits)
        print(f"{'PASS' if ok else 'FAIL'} | {question}")
        for h in hits:
            print(f"  {h['id']}: {h['source']} chunk {h['chunk']} (cosine distance {h['distance']:.4f})")
        passed = passed and ok
    return passed


def evaluate_answers(reference, hits, plain, rag):
    support = [h['id'] for h in hits if h['source'] == MANIFEST and reference in h['text']]
    retrieved = bool(support)
    plain_correct = reference.lower() in plain.lower()
    rag_correct = reference.lower() in rag.lower()
    cited = any(f'[{sid}]' in rag for sid in support)
    return retrieved, plain_correct, rag_correct, cited


def compare(write_readme=False):
    reference = expected_reference()
    hits = retrieve(QUESTION)
    # Baseline receives the question only. It never sees the expected answer or context.
    plain = generate(QUESTION)
    rag = generate(QUESTION, hits)
    retrieved, plain_correct, rag_correct, cited = evaluate_answers(reference, hits, plain, rag)
    passed = retrieved and not plain_correct and rag_correct and cited
    support = next((h for h in hits if h['source'] == MANIFEST and reference in h['text']), None)
    quote = next((line.strip() for line in support['text'].splitlines() if reference in line), '') if support else '(not retrieved)'
    def block(text):
        return '\n'.join('> ' + line for line in text.splitlines())
    report = f'''### Live RAG vs. plain LLM comparison

Run (UTC): {datetime.now(timezone.utc).isoformat(timespec='seconds')}

Model: `{LLM_MODEL}` (same model and temperature 0 for both calls; no tools).

**Question:** {QUESTION}

**Expected answer:** `{reference}`

**Plain LLM (no retrieval):**

{block(plain)}

**With RAG:**

{block(rag)}

**Supporting retrieved excerpt:**

{block(quote)}

Retrieved sources: {', '.join(f"{h['id']}={h['source']} (chunk {h['chunk']})" for h in hits)}.

| Check | Result |
|---|---|
| Exact evidence retrieved from manifest | {retrieved} |
| Plain LLM returned exact reference | {plain_correct} |
| RAG returned exact reference | {rag_correct} |
| RAG cited a supporting excerpt | {cited} |

**Comparison result: {'PASS' if passed else 'FAIL — inspect responses and retrieval; do not claim success.'}**

This is a controlled project-specific test, not a general accuracy benchmark. Exact-match and citation checks are automated; review the answer for unsupported claims.
'''
    print(report)
    if write_readme:
        text = README.read_text(encoding='utf-8')
        if START not in text or END not in text:
            raise ValueError('Comparison markers missing from README.')
        before, rest = text.split(START, 1)
        _, after = rest.split(END, 1)
        README.write_text(before + START + '\n\n' + report + '\n' + END + after, encoding='utf-8')
        print('Actual API responses and checks saved to README.md.')
    return passed
