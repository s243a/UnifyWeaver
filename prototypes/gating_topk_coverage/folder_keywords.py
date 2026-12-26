# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Folder keyword text for the title-cloud scorer (the keyword default).

Each folder gets a text

    T = "passage: " + title + " | " + path + " | " + top-15 TF-IDF keywords

where path is the folder's ancestors' titles, root first, joined by " > ", and the
keywords come from the titles of the bookmarks filed in it. A folder with no titles
gets "passage: " + title + " | " + path. Its vector is mixed into the cloud:

    folder vector = unit(unit(cloud) + w * unit(e5(T)))

The extraction (STOP, words, keywords) is ported unchanged from the local
editorial_diagnostic.py, as keyword_test.py imported it for the confirmatory keyword
test. SOURCE_DIGESTS records those files' digests as provenance; this module does not
hash to them. Document frequencies count folders that have titles, over the titles
being scored.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import re
from collections import Counter

import numpy as np

N_KW = 15
EXTRACTION_VERSION = "keyword_test_v1"
# provenance: digests of the files the confirmatory keyword test ran
SOURCE_DIGESTS = {
    "editorial_diagnostic_sha256": "c52cc089a7d7a77d94c8be6291c03ff3760a153607cc54694ca007d64dd1bde5",
    "keywords_fn_sha256": "0e5d78e385b45b8989b4aa9aa1efa41bbeda155fa50eb1566a1fafcde93cc753",
    "words_fn_sha256": "18cddb4675f271a0b16c3818006b95d1f71dedfdbe4db2dc064a2b5783a723d5",
}

STOP = set("""a an and are as at be by for from has have how in into is it its of on
or that the this to was were what when where which who why will with you your
not but can all new more than about vs via using use our their they them we
i my me do does did so if out up no yes one two three get got how""".split())


def words(s):
    return [w for w in re.findall(r"[a-z][a-z0-9+#.-]*[a-z0-9+#]|[a-z]", s.casefold())
            if len(w) >= 3 and w not in STOP]


def keywords(titles, dfc, ndoc):
    """Top-N_KW terms, exactly as editorial_diagnostic.py ranks them."""
    tf = Counter(w for x in titles for w in words(x))
    sc = sorted(tf, key=lambda w: (-(tf[w] * math.log((1 + ndoc) / (1 + dfc[w])) + 0.0), w))
    return sc[:N_KW]


def extraction_sha256():
    """Digest of this module's extraction: the stop list, words() and keywords()."""
    h = hashlib.sha256()
    h.update(" ".join(sorted(STOP)).encode())
    h.update(str(N_KW).encode())
    for fn in (words, keywords):
        h.update(inspect.getsource(fn).encode())
    return h.hexdigest()


def doc_freq(titles_by_folder):
    """Document frequencies over folders that have titles. -> (Counter, ndoc)."""
    dfc = Counter()
    nonempty = [ts for ts in titles_by_folder.values() if ts]
    for ts in nonempty:
        dfc.update(set(w for x in ts for w in words(x)))
    return dfc, len(nonempty)


def ancestors(f, parent):
    out, seen = [], {f}
    while f in parent and parent[f] not in seen:
        f = parent[f]
        seen.add(f)
        out.append(f)
    return out[::-1]


def folder_text(title, path, titles, dfc, ndoc):
    if titles:
        return "passage: " + title + " | " + path + " | " + " ".join(keywords(titles, dfc, ndoc))
    return "passage: " + title + " | " + path


def folder_texts(f_ids, folders, parent, titles_by_folder):
    """T for each folder in f_ids, with the document frequencies used."""
    dfc, ndoc = doc_freq(titles_by_folder)
    out = []
    for f in f_ids:
        path = " > ".join(folders[x] for x in ancestors(f, parent))
        out.append(folder_text(folders[f], path, titles_by_folder.get(f) or [], dfc, ndoc))
    return out, dfc, ndoc


def unit(M):
    n = np.linalg.norm(M, axis=-1, keepdims=True)
    return np.where(n > 0, M / np.where(n > 0, n, 1.0), 0.0)


def mix(cloud, t, w):
    """unit(cloud + w * t) for unit vectors; t alone where there is no cloud (None).

    w == 0 is never routed here: the caller keeps the plain cloud and its MISSING
    folders, so w = 0 is the #4547 scorer exactly.
    """
    return t if cloud is None else unit(cloud + w * t)
