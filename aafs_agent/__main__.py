"""Command line.

    python -m aafs_agent index                 # embed the AAFS README and decision log (once)
    python -m aafs_agent "question"            # one question
    python -m aafs_agent                       # chat; empty line or Ctrl+C to quit
    python -m aafs_agent memory [--forget ID]  # show or delete saved facts
"""
import argparse
import sys
import time
from pathlib import Path

from .agent import Agent
from .llm import CHAT_MODEL, EMBED_MODEL, LLMError, OllamaChat, OllamaEmbed
from .store import Store, chunk_markdown
from .tools import AAFS, Toolbox

DB = Path(__file__).resolve().parents[1] / 'data' / 'agent.sqlite'
DOCS = ['README.md', 'DECISIONS.md']


def build_index(store: Store, aafs: AAFS, embed: OllamaEmbed) -> None:
    rows = [c for name in DOCS for c in chunk_markdown((aafs.root / name).read_text(encoding='utf-8'), name)]
    t = time.perf_counter()
    vecs = []
    for i in range(0, len(rows), 16):
        vecs += embed.documents([f'{h}\n{text}' for _, h, text in rows[i:i + 16]])
    store.replace_chunks(rows, vecs)
    print(f'indexed {len(rows)} chunks of {", ".join(DOCS)} with {EMBED_MODEL} in {time.perf_counter() - t:.1f} s')


def run(agent: Agent, q: str, verbose: bool) -> None:
    t = time.perf_counter()
    ans = agent.ask(q)
    if verbose:
        for s in ans.steps:
            print(f'  -> {s.tool}({s.args})  [{s.seconds:.1f} s]\n     {s.result[:300]}', file=sys.stderr)
    print(ans.text)
    speed = f', {ans.tokens / ans.gen_seconds:.0f} tok/s' if ans.gen_seconds else ''
    tools = sum(s.seconds for s in ans.steps)
    print(f'  [{len(ans.steps)} tool calls, {time.perf_counter() - t:.1f} s total, {tools:.1f} s in tools{speed}]', file=sys.stderr)


def main() -> int:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser(description='A local LLM agent over the AAFS air-raid alert forecaster.')
    ap.add_argument('args', nargs='*', help='"index", "memory", or a question')
    ap.add_argument('-q', '--quiet', action='store_true', help='do not print tool calls')
    ap.add_argument('--forget', type=int, help='with "memory": delete the fact with this id')
    a = ap.parse_args()

    store = Store(DB)
    if a.args[:1] == ['memory']:
        if a.forget is not None:
            print('deleted' if store.forget(a.forget) else 'no such id')
        for i, f in store.facts():
            print(f'{i}: {f}')
        return 0
    try:
        aafs, embed = AAFS(), OllamaEmbed()
        if a.args[:1] == ['index']:
            build_index(store, aafs, embed)
            return 0
        if store.chunk_count() == 0:
            print('the document index is empty: run `python -m aafs_agent index` first', file=sys.stderr)
        agent = Agent(OllamaChat(), Toolbox(aafs, store, embed), store)
        print(f'model: {CHAT_MODEL} via Ollama, local', file=sys.stderr)
        if a.args:
            run(agent, ' '.join(a.args), not a.quiet)
            return 0
        while q := input('> ').strip():
            run(agent, q, not a.quiet)
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
