"""A session-local vector index. No framework or persistent student data."""
import re
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from docx import Document
from docx.table import Table


def chunks(raw):
    with ZipFile(BytesIO(raw)) as archive:
        if sum(i.file_size for i in archive.infolist()) > 30000000:
            raise ValueError("Document too large")
    section, buf = "Introduction", ""

    def split(text):
        while len(text) > 900:
            end = text.rfind(" ", 450, 900)
            end = end if end > 0 else 900
            yield section, text[:end]
            text = text[end:].strip()
        if text:
            yield section, text

    for item in Document(BytesIO(raw)).iter_inner_content():
        if isinstance(item, Table):
            yield from split(buf)
            buf = ""
            rows = iter(item.rows)
            headers = [c.text.strip() for c in next(rows).cells]
            for row in rows:
                yield from split(" | ".join(f"{h}: {c.text.strip()}"
                                            for h, c in zip(headers, row.cells)))
            continue
        line = item.text.strip()
        if not line:
            continue
        if item.style.name.startswith("Heading") or re.match(r"^\d+\.\s", line):
            yield from split(buf)
            section, buf = line, ""
        else:
            if line.endswith("?") or len(buf) + len(line) > 899:
                yield from split(buf)
                buf = ""
            buf = (buf + "\n" + line).strip()
    yield from split(buf)


STOP = set("what is the how many a an of for in on my can i do to at are university "
           "me tell about please does have has and with if not it its that this".split())


def terms(text):
    return [w.rstrip("s") for w in re.findall(r"\w+", text.lower()) if len(w) > 1 and w not in STOP]


class Index:
    """Fit a TF-IDF embedding model and rank normalized vectors by cosine."""
    def __init__(self, name, raw):
        self.name = name
        self.rows = list(chunks(raw))
        if not self.rows or len(self.rows) > 500:
            raise ValueError("Use a small text-based guide")
        docs = [terms(h + " " + t) for h, t in self.rows]
        df = Counter(w for doc in docs for w in set(doc))
        if not df or len(df) > 20000:
            raise ValueError("Invalid vocabulary size")
        self.vocab = {w: i for i, w in enumerate(df)}
        self.idf = 1 + np.log((1 + len(docs)) / (1 + np.array(list(df.values()))))
        self.matrix = np.stack([self.embed(doc) for doc in docs])

    def embed(self, words):
        v = np.zeros(len(self.vocab))
        for w, n in Counter(words).items():
            if w in self.vocab:
                v[self.vocab[w]] = 1 + np.log(n)
        v *= self.idf
        return v / (np.linalg.norm(v) or 1)

    def search(self, query):
        focus = set(terms(query)) - set("policy rule requirement minimum credit course register prerequisite information program student northstar".split())
        if focus and not focus.intersection(self.vocab):
            return []
        scores = self.matrix @ self.embed(terms(query))
        return [dict(source=self.name, section=self.rows[i][0], text=self.rows[i][1],
                     score=round(float(scores[i]), 3))
                for i in np.argsort(-scores)[:5] if scores[i] >= .09]
