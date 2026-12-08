"""Long-term memory and the document index, both in one local SQLite file.

memory: short facts about the user that the agent decided to keep ("home raion is U041").
        All of them go into the system prompt of every new conversation.
chunks: pieces of the AAFS README and decision log with their embeddings (RAG).
        Search is brute-force cosine similarity in numpy: a few hundred vectors need nothing more.
"""
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCHEMA = """
create table if not exists memory (id integer primary key, fact text not null unique, created text not null);
create table if not exists chunks (id integer primary key, source text, heading text, text text, vec blob);
"""


class Store:
    def __init__(self, file: Path | str):
        if str(file) != ':memory:':
            Path(file).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(file)
        self.db.executescript(SCHEMA)

    # --- memory
    def remember(self, fact: str) -> bool:
        fact = fact.strip()
        cur = self.db.execute('insert or ignore into memory (fact, created) values (?, ?)',
                              (fact, datetime.now(timezone.utc).isoformat(timespec='seconds')))
        self.db.commit()
        return cur.rowcount == 1

    def forget(self, fact_id: int) -> bool:
        cur = self.db.execute('delete from memory where id = ?', (fact_id,))
        self.db.commit()
        return cur.rowcount == 1

    def facts(self) -> list[tuple[int, str]]:
        return self.db.execute('select id, fact from memory order by id').fetchall()

    # --- document index
    def replace_chunks(self, rows: list[tuple[str, str, str]], vectors: list[list[float]]) -> None:
        self.db.execute('delete from chunks')
        self.db.executemany('insert into chunks (source, heading, text, vec) values (?, ?, ?, ?)',
                            [(*r, np.asarray(v, dtype=np.float32).tobytes()) for r, v in zip(rows, vectors)])
        self.db.commit()

    def chunk_count(self) -> int:
        return self.db.execute('select count(*) from chunks').fetchone()[0]

    def search(self, qvec: list[float], k: int = 4) -> list[dict]:
        rows = self.db.execute('select source, heading, text, vec from chunks').fetchall()
        if not rows:
            return []
        m = np.stack([np.frombuffer(r[3], dtype=np.float32) for r in rows])
        q = np.asarray(qvec, dtype=np.float32)
        sims = m @ q / (np.linalg.norm(m, axis=1) * np.linalg.norm(q) + 1e-9)
        top = np.argsort(-sims)[:k]
        return [{'source': rows[i][0], 'heading': rows[i][1], 'score': round(float(sims[i]), 3),
                 'text': rows[i][2]} for i in top]


def chunk_markdown(text: str, source: str, max_chars: int = 1500) -> list[tuple[str, str, str]]:
    """Split by ## / ### headings, then long sections by paragraphs. Returns (source, heading, text)."""
    out, heading, buf = [], '', []

    def flush():
        body = '\n'.join(buf).strip()
        if not body:
            return
        piece = ''
        paras = []
        for para in re.split(r'\n\s*\n', body):        # a long table or list has no blank lines: cut by lines
            while len(para) > max_chars:
                cut = para.rfind('\n', 0, max_chars)
                cut = cut if cut > 0 else max_chars
                paras.append(para[:cut])
                para = para[cut:].lstrip('\n')
            paras.append(para)
        for para in paras:
            if piece and len(piece) + len(para) > max_chars:
                out.append((source, heading, piece.strip()))
                piece = ''
            piece += para + '\n\n'
        if piece.strip():
            out.append((source, heading, piece.strip()))

    for line in text.splitlines():
        if re.match(r'#{2,3} ', line):
            flush()
            heading, buf = line.lstrip('#').strip(), []
        else:
            buf.append(line)
    flush()
    return out
