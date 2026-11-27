import argparse
import sys
from .config import TOP_K
from .corpus import prepare
from .store import ingest, retrieve
from .llm import generate
from .evaluate import compare, retrieval_checks


def show_hits(hits):
    for h in hits:
        print(f"\n[{h['id']}] {h['source']} | page {h['page']} | chunk {h['chunk']} | cosine distance {h['distance']:.4f}")
        print(h['text'])


def main():
    parser = argparse.ArgumentParser(description='Local document RAG with Groq API')
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'ingest', 'evaluate'):
        sub.add_parser(name)
    for name in ('retrieve', 'ask', 'plain'):
        cmd = sub.add_parser(name)
        cmd.add_argument('question')
        if name != 'plain':
            cmd.add_argument('--top-k', type=int, default=TOP_K)
    cmd = sub.add_parser('compare')
    cmd.add_argument('--write-readme', action='store_true')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            prepare()
        elif args.command == 'ingest':
            ingest()
        elif args.command == 'evaluate':
            return 0 if retrieval_checks() else 1
        elif args.command == 'compare':
            return 0 if compare(args.write_readme) else 1
        elif args.command == 'plain':
            print(generate(args.question))
        else:
            hits = retrieve(args.question, args.top_k)
            show_hits(hits)
            if args.command == 'ask':
                print('\nANSWER:\n' + generate(args.question, hits))
    except Exception as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
