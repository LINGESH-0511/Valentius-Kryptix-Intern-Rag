import re
import unittest
from rag.chunking import split_text
from rag.llm import messages
from rag.evaluate import evaluate_answers


class FakeTokenizer:
    def __call__(self, text, **kwargs):
        return {'offset_mapping': [m.span() for m in re.finditer(r'\S+', text)]}


class CoreTests(unittest.TestCase):
    def test_chunk_overlap(self):
        text = ' '.join(str(i) for i in range(1000))
        chunks = split_text(text, FakeTokenizer(), 'test.txt')
        self.assertEqual([c.tokens for c in chunks], [350, 350, 350, 130])
        self.assertEqual(chunks[0].text.split()[-60:], chunks[1].text.split()[:60])
        self.assertEqual(chunks[-1].text.split()[-1], '999')

    def test_empty_and_invalid(self):
        self.assertEqual(split_text(' ', FakeTokenizer(), 'empty.txt'), [])
        with self.assertRaises(ValueError):
            split_text('x', FakeTokenizer(), 'x', size=10, overlap=10)

    def test_prompt_context(self):
        hits = [{'id': 'S1', 'source': 'corpus_manifest.md', 'page': 0, 'chunk': 1, 'text': 'Secret reference XYZ'}]
        self.assertNotIn('XYZ', str(messages('Question?')))
        self.assertIn('XYZ', str(messages('Question?', hits)))
        self.assertIn('[S1]', str(messages('Question?', hits)))

    def test_comparison(self):
        hits = [{'id': 'S1', 'source': 'corpus_manifest.md', 'text': 'RAG-123'}]
        self.assertEqual(evaluate_answers('RAG-123', hits, 'Unknown', 'RAG-123 [S1]'), (True, False, True, True))
        self.assertEqual(evaluate_answers('RAG-123', hits, 'RAG-123', 'RAG-123 [S2]'), (True, True, True, False))


if __name__ == '__main__':
    unittest.main()
