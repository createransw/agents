#!/usr/bin/env python3
"""Граф знаний «Онегина» для канала графа: связывание запроса с узлами и обход связей «ответ на» и «привело к».

Класс Onegin перенесён без изменений из lecture7/scripts/graph_experiments.py (лекция 7).
Граф взят из туториала по SPARQL: ручная разметка data/onegin_relations.ttl и текстовый слой data/onegin_text.ttl.
"""
import csv, pathlib, re, sys

import networkx as nx
import rdflib

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
from search_bm25 import Pipeline  # noqa: E402

PIPE = Pipeline()


def stems(text):
    return set(PIPE(text))


def sh(x):
    return str(x).split("#")[-1].split("/")[-1]


# ------------------------------------------------------------------ граф «Онегина»
class Onegin:
    ENT_TYPES = {"ГлавныйГерой", "Второстепенный", "Место", "Праздник", "Объяснение", "Событие", "Письмо"}
    SKIP = {"type", "label", "altLabel", "вСтрофах", "глава", "subClassOf", "subPropertyOf"}

    def __init__(self):
        self.g = rdflib.Graph(); self.g.parse(DATA / "onegin_relations.ttl")
        self.t = rdflib.Graph(); self.t.parse(DATA / "onegin_text.ttl")
        rows = list(csv.DictReader(open(DATA / "onegin_stanzas.csv", encoding="utf-8")))
        self.order = {r["id"]: k for k, r in enumerate(rows)}
        self.first = {r["id"]: r["название"] for r in rows}
        self.labels, self.kind, self.main = {}, {}, {}
        for s, p, o in self.g:
            if sh(p) in ("label", "altLabel") and isinstance(o, rdflib.Literal):
                self.labels.setdefault(sh(s), []).append(str(o))
            if sh(p) == "label" and isinstance(o, rdflib.Literal):
                self.main[sh(s)] = str(o)
            if sh(p) == "type":
                self.kind.setdefault(sh(s), set()).add(sh(o))
        ev_types = {"Праздник", "Объяснение", "Событие", "Письмо"}
        self.ents = sorted(e for e, k in self.kind.items() if k & self.ENT_TYPES)
        self.events = sorted(e for e in self.ents if self.kind[e] & ev_types)
        ents = set(self.ents)
        self.facts = sorted({(sh(s), sh(p), sh(o)) for s, p, o in self.g
                             if sh(p) not in self.SKIP and sh(s) in ents and sh(o) in ents})
        self.stanzas = {}
        for s, p, o in self.g:
            if sh(p) == "вСтрофах":
                self.stanzas.setdefault(sh(s), []).append(self.sid(o))
        self.mentions = {}
        for s, p, o in self.t:
            if sh(p) == "упомянут":
                self.mentions.setdefault(sh(s), []).append(self.sid(o))
        for d in (self.stanzas, self.mentions):
            for k in d:
                d[k] = sorted(set(d[k]), key=lambda x: self.order.get(x, 10 ** 6))

    @staticmethod
    def sid(uri):
        return sh(uri).replace("строфа_", "").replace("_", ".")

    def label(self, e):
        return self.main.get(e) or self.labels.get(e, [e])[0]

    def objects(self, s, p):
        return [o for (a, b, o) in self.facts if a == s and b == p]

    def link(self, text, pool=None):
        """Кандидаты по подписи, затем переранжирование по свойству «автор»."""
        q = stems(text); out = []
        for e in (pool or self.ents):
            best = (0.0, 0)
            for l in self.labels.get(e, []):
                ls = stems(l)
                if ls:
                    best = max(best, (len(q & ls) / len(ls), len(q & ls)))
            if best[1] >= 1 and best[0] >= 0.5:
                bonus = 0.5 if any(stems(" ".join(self.labels.get(a, []))) & q for a in self.objects(e, "автор")) else 0.0
                out.append({"узел": e, "подпись": self.label(e), "по_подписи": round(best[0], 2), "по_автору": bonus,
                            "итог": round(best[0] + bonus, 2)})
        return sorted(out, key=lambda x: (-x["итог"], x["узел"]))

    RELATIONS = [("ответНа", re.compile(r"\bответ\w*\b.*?\bна\b(?P<obj>.+)", re.I)),
                 ("привелоК", re.compile(r"\bпривел\w*\b.*?\bк\b(?P<obj>.+)", re.I))]

    def search(self, text, k=10):
        """Канал графа: связь из запроса, связывание объекта, обход; строфы событий и упоминаний."""
        trace = {"запрос": text}
        for prop, pat in self.RELATIONS:
            m = pat.search(text)
            if m:
                obj = self.link(m.group("obj"), self.events)
                trace.update({"связь": prop, "объект_фраза": m.group("obj").strip(), "кандидаты": obj[:3]})
                if obj:
                    target = obj[0]["узел"]
                    if prop == "привелоК":
                        H = nx.DiGraph([(a, o) for a, b, o in self.facts if b == "привелоК"])
                        dist = nx.single_source_shortest_path_length(H.reverse(), target) if target in H else {target: 0}
                        nodes = sorted(dist, key=lambda x: dist[x])
                    else:
                        nodes = [a for a, b, o in self.facts if b == prop and o == target]
                    trace["узлы"] = nodes
                    return self.collect(nodes, k), trace
        cands = self.link(text)
        trace["кандидаты"] = cands[:5]
        nodes = [c["узел"] for c in cands if c["узел"] in self.events] or [c["узел"] for c in cands]
        trace["узлы"] = nodes
        return self.collect(nodes, k), trace

    def collect(self, nodes, k):
        out = []
        for n in nodes:
            for s in self.stanzas.get(n, []) if n in self.events else self.mentions.get(n, []):
                if s not in out:
                    out.append(s)
        return out[:k]
