#!/usr/bin/env python3
"""Агент читателя «Евгения Онегина»: инструменты лекций 4–7, тот же агент, что в lecture7/scripts/agent_l7.py.

Данные лежат в data/ (копии из lecture7):
  onegin_stanzas.csv     358 строф и два письма (3.ПТ, 8.ПО), обозначения «глава.строфа»
  onegin_relations.ttl   граф знаний туториала по SPARQL: 26 сущностей, 12 событий, связи «ответ на», «привело к», «участник»
  onegin_text.ttl        текстовый слой графа: строфы, номера, упоминания героев
  emb_bgem3.npy          векторы BGE-M3 строф, emb_onegin_q_bgem3.npy и emb_ids.json векторы запросов выборки
  qa_onegin.csv          16 вопросов к роману с эталонными ответами и ключами (лекция 7)

Инструмент       лекция  что делает
search_words     5       поиск по словам BM25F
search_vectors   6       поиск по смыслу: косинус векторов BGE-M3
graph_search     7       канал графа: связывание запроса с узлами, обход связей «ответ на» и «привело к», строфы событий
get_stanza       7       полный текст строфы по номеру
sparql_query     4       любой запрос SELECT или ASK к графу романа
"""
import contextlib, csv, json, os, pathlib, re, sys

import numpy as np
import rdflib

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
for _k, _v in (("USE_TF", "0"), ("TRANSFORMERS_NO_TF", "1"), ("TOKENIZERS_PARALLELISM", "false")):
    os.environ.setdefault(_k, _v)
from search_bm25 import Pipeline, Index  # noqa: E402
import onegin_graph as gx  # noqa: E402

DOMAIN = "onegin"
AGENTS_MD = HERE / "onegin" / "AGENTS.md"
PREFIXES = ("PREFIX : <http://example.org/onegin#>\nPREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
            "PREFIX skos: <http://www.w3.org/2004/02/skos/core#>\n")

ROWS = list(csv.DictReader(open(DATA / "onegin_stanzas.csv", encoding="utf-8")))
IDS = [r["id"] for r in ROWS]
FIRST = {r["id"]: r["название"] for r in ROWS}
TEXT = {r["id"]: r["текст"] for r in ROWS}
IDX = Index([{"название": r["название"], "текст": r["текст"]} for r in ROWS], Pipeline(),
            {"название": 2.0, "текст": 1.0}, IDS)
OG = gx.Onegin()
G = OG.g + OG.t                                       # граф для SPARQL: разметка и текстовый слой
E = np.load(DATA / "emb_bgem3.npy")
QV = np.load(DATA / "emb_onegin_q_bgem3.npy")
EMB_IDS = json.load(open(DATA / "emb_ids.json", encoding="utf-8"))
QUERIES = {q["запрос"]: q["id"] for q in csv.DictReader(open(DATA / "queries_onegin.csv", encoding="utf-8"))}
QUERIES.update({v: k for k, v in EMB_IDS["extra_onegin"].items()})
STANZA = re.compile(r"\d\.(?:[IVXLC]+|ПТ|ПО)")
_bge = []


def ids_in(text):
    return STANZA.findall(str(text))


def source_text(i):
    return TEXT.get(i, "")


def _vector(query):
    """Вектор запроса: готовый для запросов выборки, иначе модель BGE-M3 из локального кэша."""
    if query in QUERIES:
        return QV[EMB_IDS["onegin_query_ids"].index(QUERIES[query])]
    if not _bge:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        with contextlib.redirect_stdout(sys.stderr):
            from sentence_transformers import SentenceTransformer
            _bge.append(SentenceTransformer("BAAI/bge-m3", device="cpu"))
    with contextlib.redirect_stdout(sys.stderr):
        return _bge[0].encode([query], normalize_embeddings=True)[0]


def search_words(query: str, k: int = 5):
    return [{"строфа": d, "первая строка": FIRST[d], "оценка": round(s, 2)} for d, s in IDX.bm25f(query, k=int(k))]


def search_vectors(query: str, k: int = 5):
    s = E @ _vector(query)
    return [{"строфа": IDS[i], "первая строка": FIRST[IDS[i]], "косинус": round(float(s[i]), 3)}
            for i in np.argsort(-s)[:int(k)]]


def graph_search(query: str, k: int = 10):
    res, tr = OG.search(query, k=int(k))
    out = {"узлы": [OG.label(n) for n in tr.get("узлы", [])],
           "строфы": [{"строфа": s, "первая строка": FIRST.get(s, "")} for s in res]}
    if tr.get("связь"):
        out["связь"] = OG.labels.get(tr["связь"], [tr["связь"]])[0]
        out["объект"] = tr["кандидаты"][0]["подпись"] if tr.get("кандидаты") else None
    return out


def get_stanza(stanza_id: str):
    sid = str(stanza_id).strip().strip("[]")
    if sid not in TEXT:
        return {"ошибка": f"строфы {stanza_id} нет: обозначения вида 4.XII, 3.ПТ, 8.ПО"}
    return {"строфа": sid, "текст": TEXT[sid]}


def sparql_query(query: str, limit: int = 20):
    text = query.strip()
    if not re.match(r"(?is)^\s*(PREFIX\s+\S*\s*<[^>]*>\s*)*(SELECT|ASK)\b", text):
        return {"ошибка": "разрешены только запросы SELECT и ASK"}
    if "PREFIX :" not in text:
        text = PREFIXES + text
    try:
        res = G.query(text)
    except Exception as e:
        return {"ошибка": f"{type(e).__name__}: {str(e)[:200]}"}
    if res.type == "ASK":
        return {"ответ": bool(res.askAnswer)}
    short = lambda x: gx.Onegin.sid(x) if "строфа_" in str(x) else gx.sh(x)
    rows = [{str(v): short(row[v]) for v in res.vars if row[v] is not None} for row in res]
    return {"строк": len(rows), "строки": rows[:int(limit)]}


def _fn(name, description, props, required):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": props, "required": required}}}


Q = {"query": {"type": "string", "description": "запрос словами"},
     "k": {"type": "integer", "description": "сколько строф вернуть, по умолчанию 5"}}
TOOLS = [
    _fn("search_words",
        "Поиск по словам (BM25F) по 360 строфам «Евгения Онегина». На 16 запросах лекции 5 NDCG@10 = 0,69. "
        "Находит цитаты и редкие слова. Пересказа своими словами не знает.", Q, ["query"]),
    _fn("search_vectors",
        "Поиск по смыслу (BGE-M3, косинус). На тех же 16 запросах NDCG@10 = 0,65. Находит события и описания "
        "без общих слов. Плохо находит цитаты. Выдача не бывает пустой.", Q, ["query"]),
    _fn("graph_search",
        "Поиск по связям графа знаний: события романа, их причины и ответы на письма. Распознаёт связи «ответ на» "
        "и «привело к». На вопросах о событиях с размеченными связями NDCG@10 от 0,69 до 1,0, в среднем по 16 "
        "запросам 0,25: цитат и описаний в графе нет, для них вызывай search_words и search_vectors.", Q, ["query"]),
    _fn("get_stanza", "Полный текст строфы по обозначению «глава.строфа», например 4.XII или 3.ПТ.",
        {"stanza_id": {"type": "string", "description": "обозначение строфы"}}, ["stanza_id"]),
    _fn("sparql_query",
        "Запрос SPARQL SELECT или ASK к графу романа, префикс : подставляется сам. Классы: :Персонаж, :ГлавныйГерой, "
        ":Событие, :Объяснение, :Письмо, :Место, :Строфа. Свойства: :участник, :ответНа, :привелоК, :вСтрофах, "
        ":следует, :место, :автор, :адресат, :секундант, :друг, :сестра, :упомянут, :текст, :номер, rdfs:label. "
        "Возвращает не больше 20 строк.",
        {"query": {"type": "string", "description": "текст запроса SPARQL"}}, ["query"]),
]
IMPL = {"search_words": search_words, "search_vectors": search_vectors, "graph_search": graph_search,
        "get_stanza": get_stanza, "sparql_query": sparql_query}
ID_RE = STANZA

SCENARIOS = {
    "ответ": ("Как Онегин ответил на письмо Татьяны?",
              [("search_vectors", {"query": "ответ Онегина на письмо Татьяны", "k": 3}),
               ("graph_search", {"query": "ответ Онегина на письмо Татьяны"}),
               ("get_stanza", {"stanza_id": "4.XII"})],
              "Онегин ответил Татьяне при встрече в саду: «Вы ко мне писали, не отпирайтесь» [4.XII]. "
              "Его исповедь продолжается в строфах [4.XIII] и [4.XIV]."),
    "цепочка": ("Что привело к гибели Ленского?",
                [("graph_search", {"query": "Что привело к гибели Ленского", "k": 12})],
                "На именинах Татьяны [5.XXV] Онегин танцует с Ольгой [5.XLI], Ленский вызывает его "
                "на дуэль [6.IX], и на дуэли [6.XXIX] Ленский погибает [6.XXXI]."),
    "память": ("Как Онегин ответил на письмо Татьяны?",
               [("search_vectors", {"query": "ответ Онегина на письмо Татьяны", "k": 3})],
               "Татьяна ждала ответа и не дождалась [3.XXXVI]. Онегин объяснился с ней в саду [4.XII]."),
}

if __name__ == "__main__":
    print(graph_search("Как Онегин ответил на письмо Татьяны"))
    print(sparql_query("SELECT ?e ?s WHERE { ?e :ответНа :письмо_Татьяны ; :вСтрофах ?s }"))
