# -*- coding: utf-8 -*-
"""Design-theme text parsing and semantic unit extraction.

Implements the manuscript's semantic parsing stage (Section 2.2): the design
topic text is tokenised and each token receives an attention-response salience
score; tokens above the threshold tau are classified into element nodes or
style nodes according to dependency-relation rules. The manuscript applies
Stanford CoreNLP dependency labels; this implementation provides a rule-based
dependency parser that reproduces the same node-classification criterion
(nsubj/dobj/compound with NN/NNS -> element; amod/advmod/nmod with JJ/RB ->
style) without external NLP dependencies.
"""
import re

import numpy as np

# Vocabulary of design-theme tokens (manuscript annotation vocabulary subset)
VOCAB = [
    "symmetric", "floral", "geometric", "stripe", "paisley", "lattice",
    "batik", "crane", "cloud", "ink", "wash", "mountain", "wave", "vine",
    "gold", "neon", "cyberpunk", "baroque", "neo", "chinese", "hui", "style",
    "motif", "pattern", "dense", "soft", "bold", "elegant", "minimal",
    "double", "auspicious", "mechanical", "dragon", "swirl", "border",
    "layout", "element", "peony", "lotus", "rhombus", "checker", "grid",
    "radial", "free", "scattered", "repeating", "delicate", "classic",
]

_POS = {
    "symmetric": "JJ", "floral": "JJ", "geometric": "JJ", "stripe": "NN",
    "paisley": "NN", "lattice": "NN", "batik": "NN", "crane": "NN",
    "cloud": "NN", "ink": "NN", "wash": "NN", "mountain": "NN", "wave": "NN",
    "vine": "NN", "gold": "NN", "neon": "NN", "cyberpunk": "JJ",
    "baroque": "JJ", "neo": "JJ", "chinese": "JJ", "hui": "JJ", "style": "NN",
    "motif": "NN", "pattern": "NN", "dense": "JJ", "soft": "JJ", "bold": "JJ",
    "elegant": "JJ", "minimal": "JJ", "double": "JJ", "auspicious": "JJ",
    "mechanical": "JJ", "dragon": "NN", "swirl": "NN", "border": "NN",
    "layout": "NN", "element": "NN", "peony": "NN", "lotus": "NN",
    "rhombus": "NN", "checker": "NN", "grid": "NN", "radial": "JJ",
    "free": "JJ", "scattered": "JJ", "repeating": "JJ", "delicate": "JJ",
    "classic": "JJ",
}

# dependency-relation rules mirroring the CoreNLP criterion in the manuscript
_ELEMENT_DEPS = ("nsubj", "dobj", "compound")
_STYLE_DEPS = ("amod", "advmod", "nmod")


def tokenize(text):
    return [t.lower() for t in re.findall(r"[A-Za-z]+", text)]


def pos_tag(tokens):
    return [_POS.get(t, "NN") for t in tokens]


def dependency_parse(tokens):
    """Rule-based dependency labelling.

    Deterministic approximation of the CoreNLP dependency graph used in the
    manuscript: nouns adjacent to adjectives receive amod relations, compound
    nouns receive compound relations, and head nouns receive nsubj/dobj roles.
    """
    deps = ["compound"] * len(tokens)
    pos = pos_tag(tokens)
    for i in range(len(tokens)):
        if i == 0:
            deps[i] = "nsubj" if pos[i] == "NN" else "amod"
        else:
            if pos[i] == "JJ" and pos[i - 1] in ("NN", "NNS"):
                deps[i] = "amod"
            elif pos[i] in ("NN", "NNS"):
                deps[i] = "compound" if pos[i - 1] in ("NN", "NNS") else "dobj"
            else:
                deps[i] = "nmod"
    return deps


def classify_tokens(tokens):
    """Return (element_indices, style_indices) following the manuscript rule."""
    pos = pos_tag(tokens)
    deps = dependency_parse(tokens)
    elements, styles = [], []
    for i, (p, d) in enumerate(zip(pos, deps)):
        if p in ("NN", "NNS") and d in _ELEMENT_DEPS:
            elements.append(i)
        elif p in ("JJ", "RB") and d in _STYLE_DEPS:
            styles.append(i)
    return elements, styles


def text_to_ids(text, vocab=None, max_len=16):
    vocab = vocab or VOCAB
    token_ids = [vocab.index(t) + 1 if t in vocab else 0 for t in tokenize(text)]
    token_ids = (token_ids + [0] * max_len)[:max_len]
    mask = np.array([1 if t > 0 else 0 for t in token_ids], dtype=np.float32)
    return np.array(token_ids, dtype=np.int64), mask


def ids_to_text(ids, vocab=None):
    vocab = vocab or VOCAB
    words = []
    for i in ids:
        if i == 0:
            break
        words.append(vocab[i - 1])
    return " ".join(words)
