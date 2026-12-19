"""Четыре инструмента каталога усилителей. Основа: lecture_11/scripts/kg_tools.py."""
import io
import json
import re
import threading
from decimal import Decimal
from itertools import islice
from pathlib import Path

from owlready2 import World, sync_reasoner
from rdflib import Graph, Literal, Namespace, OWL, RDF, RDFS, URIRef
from rdflib.plugins.sparql import prepareQuery

from search_bm25 import Index, Pipeline
from verify import check

SERVER_NAME = "audio-kg"
SERVER_VERSION = "1.0"
INSTRUCTIONS = ("Ищи устройства через search, читай карточку через get_record, уточняй связи через sparql_query. "
                "Ссылайся на записи в виде [ST70]. Перед ответом вызови verify_answer с тем же trace.")
LIMIT_MAX = 100
UPDATE_WORDS = re.compile(r"(?i)\b(INSERT|DELETE|LOAD|CLEAR|DROP|CREATE|ADD|MOVE|COPY|WITH)\b")
BASE = "http://audio"
A = Namespace(BASE + "#")
FOLDER = Path(__file__).resolve().parents[1] / "anthology"


def load_graph():
    # Protégé экспортирует OWL/XML, reason.py — RDF/XML. Owlready2 читает оба.
    catalog, inferred = FOLDER / "catalog.owl", FOLDER / "inferred.owl"
    world = World()
    # Без базового IRI ссылки #ST70 станут file://…, а свойства потеряют префикс a:.
    xml = catalog.read_bytes()
    root = xml.split(b"<rdf:RDF", 1)[1].split(b">", 1)[0]
    defaults = b""
    if b"xmlns=" not in root:
        defaults += f' xmlns="{A}"'.encode()
    if b"xml:base=" not in root:
        defaults += f' xml:base="{BASE}"'.encode()
    xml = xml.replace(b"<rdf:RDF", b"<rdf:RDF" + defaults, 1)
    if not defaults and inferred.exists() and inferred.stat().st_mtime >= catalog.stat().st_mtime:
        world.get_ontology(inferred.as_uri()).load()
        graph = Graph().parse(data=xml, format="xml")
    else:
        ontology = world.get_ontology(BASE).load(fileobj=io.BytesIO(xml))
        sync_reasoner([ontology], infer_property_values=True, debug=0)
        graph = Graph()
    graph += world.as_rdflib_graph()
    return graph


GRAPH = load_graph()


def short(value):
    if isinstance(value, URIRef) and value.startswith(A):
        return str(value)[len(A):]
    return str(value)


def record(node):
    labels = sorted(map(str, GRAPH.objects(node, RDFS.label)))
    types = sorted(short(t) for t in GRAPH.objects(node, RDF.type)
                   if isinstance(t, URIRef) and t.startswith(A))
    return {"id": short(node), "название": " / ".join(labels), "типы": types}


RECORDS = {short(x): record(x) for x in sorted(GRAPH.subjects(RDF.type, OWL.NamedIndividual))
           if x.startswith(A)}


def full_record(record_id, *, use_labels=True):
    """Карточка ресурса: свойства экземпляра и связи в обоих направлениях."""
    row = RECORDS[record_id].copy()
    node = A[record_id]
    data, outgoing, incoming = {}, {}, {}
    for prop in sorted(set(GRAPH.predicates(node)) - {RDF.type, RDFS.label}):
        label = GRAPH.value(prop, RDFS.label) if use_labels else None
        key = str(label) if label else short(prop)
        if use_labels and prop == RDFS.comment:
            key = "Комментарий"
        elif label:
            key = f"{key} ({short(prop)})"
        values = []
        for obj in sorted(GRAPH.objects(node, prop)):
            if isinstance(obj, Literal):
                value = obj.toPython()
                values.append(float(value) if isinstance(value, Decimal) else value)
            elif isinstance(obj, URIRef):
                outgoing.setdefault(key, []).append(short(obj))
        if values:
            data[key] = values[0] if len(values) == 1 else values
    for subject, prop in sorted(GRAPH.subject_predicates(node)):
        if isinstance(subject, URIRef) and short(subject) in RECORDS:
            incoming.setdefault(short(prop), []).append(short(subject))
    return {**row, "характеристики": data, "связи": outgoing, "обратные связи": incoming}


def document(row):
    types = [str(label) for t in row["типы"] for label in GRAPH.objects(A[t], RDFS.label)]
    return {"название": row["id"] + " " + row["название"], "тип": " ".join(types)}


INDEX = Index([document(r) for r in RECORDS.values()], Pipeline(),
              {"название": 2, "тип": 1}, list(RECORDS))
VOCAB = " ".join(sorted(short(node) for kind in (OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty)
                        for node in GRAPH.subjects(RDF.type, kind) if node.startswith(A)))

_traces = {}
_counter = [0]
_lock = threading.Lock()


class ToolError(Exception):
    """Ошибка выполнения инструмента: текст уходит модели с isError=true, чтобы она исправила вызов."""


# ---------------------------------------------------------------- описания инструментов в формате MCP
TRACE_PROP = {"type": "string", "description": "идентификатор протокола вызовов из прошлого результата; "
                                               "в первом вызове не передаётся"}
READ_ONLY = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}

TOOLS = [
    {"name": "search",
     "title": "Поиск по аудиокаталогу",
     "description": "BM25 по названиям, типам и идентификаторам. Возвращает id для SPARQL и ссылок.",
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "вопрос или ключевые слова"},
         "k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5, "description": "сколько записей вернуть"},
         "trace": TRACE_PROP}, "required": ["query"], "additionalProperties": False},
     "outputSchema": {"type": "object", "properties": {
         "trace": {"type": "string"}, "результаты": {"type": "array", "items": {"type": "object"}}},
         "required": ["trace", "результаты"]},
     "annotations": READ_ONLY},
    {"name": "get_record",
     "title": "Карточка устройства или отдельное поле",
     "description": ("Для характеристик одного объекта укажи record_id. Без field вернётся вся карточка. "
                     "Тираж — productionQuantity, мощность — outputPower, компоненты — hasComponent, "
                     "совместимость — compatibleWith, выпуск в 2026 году — producedIn2026."),
     "inputSchema": {"type": "object", "properties": {
         "record_id": {"type": "string", "description": "id записи, например ST70"},
         "field": {"type": "string", "description": "необязательное имя свойства, например outputPower"},
         "trace": TRACE_PROP}, "required": ["record_id"], "additionalProperties": False},
     "outputSchema": {"type": "object", "properties": {
         "trace": {"type": "string"}, "id": {"type": "string"}, "название": {"type": "string"}},
         "required": ["trace", "id", "название"]},
     "annotations": READ_ONLY},
    {"name": "sparql_query",
     "title": "Запрос SPARQL к графу",
     "description": ("Только SELECT и ASK. Префикс a: задан. Например: SELECT ?amp WHERE "
                     "{ ?amp a:compatibleWith a:MR73 }. Совместимость только по интерфейсу. "
                     "Классы и свойства: " + VOCAB),
     "inputSchema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "текст запроса SELECT или ASK"},
         "limit": {"type": "integer", "minimum": 1, "maximum": LIMIT_MAX, "default": 20},
         "trace": TRACE_PROP}, "required": ["query"], "additionalProperties": False},
     "outputSchema": {"type": "object", "properties": {
         "trace": {"type": "string"}, "строк": {"type": "integer"},
         "строки": {"type": "array", "items": {"type": "object"}}, "ответ": {"type": "boolean"}},
         "required": ["trace"]},
     "annotations": READ_ONLY},
    {"name": "verify_answer",
     "title": "Проверка ответа",
     "description": ("Проверяет ссылки [id] по результатам поиска, get_record и SELECT с тем же trace. "
                     "Если ответа нет, напиши «В данных ответа нет»."),
     "inputSchema": {"type": "object", "properties": {
         "answer": {"type": "string", "description": "полный текст ответа"},
         "trace": {"type": "string", "description": "идентификатор протокола вызовов, по которому строился ответ"}},
         "required": ["answer", "trace"], "additionalProperties": False},
     "outputSchema": {"type": "object", "properties": {
         "trace": {"type": "string"}, "итог": {"type": "string", "enum": ["принят", "отклонён", "отказ"]},
         "ссылки": {"type": "array", "items": {"type": "string"}},
         "замечания": {"type": "array", "items": {"type": "string"}}},
         "required": ["trace", "итог", "замечания"]},
     "annotations": READ_ONLY},
]
TOOL_BY_NAME = {t["name"]: t for t in TOOLS}


# ---------------------------------------------------------------- протокол вызовов (trace)
def _trace(trace):
    with _lock:
        if trace:
            if trace not in _traces:
                raise ToolError(f"неизвестный trace {trace}: начните с вызова без trace и передавайте полученный")
            return trace
        _counter[0] += 1                           # номер в пределах процесса: повторный прогон даёт те же trace
        t = f"t-{_counter[0]:04d}"
        _traces[t] = []
        return t


def _log(trace, name, args, result):
    with _lock:
        _traces[trace].append((name, json.dumps(args, ensure_ascii=False), json.dumps(result, ensure_ascii=False)))


def reset_traces():
    with _lock:
        _traces.clear()
        _counter[0] = 0


# ---------------------------------------------------------------- проверка аргументов по inputSchema
def validate(name, args):
    """Проверка аргументов по inputSchema: ошибка уходит модели как ошибка выполнения (редакция 2025-11-25)."""
    schema = TOOL_BY_NAME[name]["inputSchema"]
    props, req = schema.get("properties", {}), schema.get("required", [])
    if not isinstance(args, dict):
        raise ToolError("аргументы должны быть объектом JSON")
    extra = [k for k in args if k not in props]
    if extra:
        raise ToolError(f"лишние аргументы {', '.join(extra)}; допустимы: {', '.join(props) or 'нет'}")
    missing = [k for k in req if k not in args or args[k] in (None, "")]
    if missing:
        raise ToolError(f"не хватает аргументов: {', '.join(missing)}")
    for k, v in args.items():
        p = props[k]
        if p.get("type") == "integer":
            if isinstance(v, bool) or not isinstance(v, int):
                if isinstance(v, str) and v.strip().isdigit():
                    args[k] = v = int(v)
                else:
                    raise ToolError(f"{k} должен быть целым числом")
            if "minimum" in p and v < p["minimum"] or "maximum" in p and v > p["maximum"]:
                raise ToolError(f"{k} должен быть от {p.get('minimum')} до {p.get('maximum')}")
        if p.get("type") == "string":
            if not isinstance(v, str):
                raise ToolError(f"{k} должен быть строкой")
            if "pattern" in p and not re.match(p["pattern"], v.strip()):
                raise ToolError(f"{k}={v!r} не подходит под шаблон: {p.get('description', p['pattern'])}")
    return args


def search(query, k=5, trace=None):
    tr = _trace(trace)
    rows = [RECORDS[key] for key, _ in INDEX.bm25f(query, k=k)]
    _log(tr, "search", {"query": query, "k": k}, {"результаты": rows})
    return {"trace": tr, "результаты": rows}


def t_get_record(record_id, field=None, trace=None):
    tr = _trace(trace)
    record_id = record_id.strip().removeprefix("a:")
    if record_id not in RECORDS:
        raise ToolError(f"Запись {record_id} не найдена. Уточни id через search.")
    row = full_record(record_id, use_labels=field is None)
    if field is not None:
        field = field.strip().removeprefix("a:")
        fields = dict(row)
        for section in ("характеристики", "связи", "обратные связи"):
            fields.update(row[section])
        if field not in fields:
            raise ToolError(f"У {record_id} нет поля {field}. Доступны: {', '.join(fields)}")
        row = {"id": record_id, "название": row["название"], field: fields[field]}
    _log(tr, "get_record", {"record_id": record_id, "field": field}, {"результаты": [row]})
    return {"trace": tr, **row}


def _check_local(node):
    """Проверяем дерево запроса, включая SERVICE внутри подзапросов."""
    if isinstance(node, dict):
        if getattr(node, "name", "") == "ServiceGraphPattern":
            raise ToolError("SERVICE запрещён: сервер не обращается к чужим точкам доступа")
        if getattr(node, "name", "") == "DatasetClause":
            raise ToolError("FROM запрещён: сервер работает только с локальным графом")
        for value in node.values():
            _check_local(value)
    elif isinstance(node, (tuple, list)):
        for value in node:
            _check_local(value)


def sparql_query(query, limit=20, trace=None):
    try:
        prepared = prepareQuery(query, initNs={"a": A})
    except Exception as exc:
        body = re.sub(r'<[^>]*>|"[^"]*"|#[^\n]*', " ", query)
        if UPDATE_WORDS.search(body):
            raise ToolError("запрос изменяет граф: разрешены только SELECT и ASK") from exc
        raise ToolError(f"{type(exc).__name__}: {str(exc)[:200]}. Схема графа — ресурс audio://graph/schema") from exc
    _check_local(prepared.algebra)
    if prepared.algebra.name not in {"SelectQuery", "AskQuery"}:
        raise ToolError("разрешены только запросы SELECT и ASK. Схема графа — ресурс audio://graph/schema")
    tr = _trace(trace)
    result = GRAPH.query(prepared)
    if result.type == "ASK":
        _log(tr, "sparql_query", {"query": query, "limit": limit}, {"ответ": result.askAnswer})
        return {"trace": tr, "ответ": result.askAnswer}
    rows, ids = [], set()
    for row in islice(result, limit):
        values = row.asdict()
        rows.append({k: short(v) for k, v in values.items()})
        ids.update(short(v) for v in values.values()
                   if isinstance(v, URIRef) and v.startswith(A) and short(v) in RECORDS)
    # В журнале отличаем IRI записей от строковых литералов с таким же текстом.
    _log(tr, "sparql_query", {"query": query, "limit": limit},
         {"строк": len(rows), "строки": rows, "ids": sorted(ids)})
    return {"trace": tr, "строк": len(rows), "строки": rows}


class AudioDomain:
    """Адаптер каталога для verify.check из лекции 9."""

    @staticmethod
    def ids_in(text):
        if text.startswith(('{"результаты":', '{"строк":', '{"ответ":')) and text.endswith("}"):
            result = json.loads(text)
            return result.get("ids", []) + [row["id"] for row in result.get("результаты", [])]
        # В ссылках сохраняем и неизвестные id, чтобы check мог их отклонить.
        return re.findall(r"[\w.-]+", text)

    @staticmethod
    def source_text(record_id):
        row = RECORDS.get(record_id)
        return " ".join(document(row).values()) if row else ""


dom = AudioDomain()


def t_verify_answer(answer, trace):
    tr = _trace(trace)
    with _lock:
        results = list(_traces[tr])
    v = check(answer, results, dom)
    return {"trace": tr, "итог": v["итог"], "ссылки": v.get("ссылки", []), "замечания": v.get("замечания", [])}


verify_answer = t_verify_answer
IMPL = {"search": search, "get_record": t_get_record, "sparql_query": sparql_query, "verify_answer": t_verify_answer}


def call_tool(name, args):
    """Вызов инструмента по имени: (структурированный результат, признак ошибки выполнения).

    Неизвестное имя — ошибка протокола: вызывающий отвечает кодом -32602 (KeyError).
    Ошибка проверки аргументов или выполнения — результат с isError=true и текстом для модели.
    """
    if name not in IMPL:
        raise KeyError(name)
    try:
        args = validate(name, dict(args or {}))
        return IMPL[name](**args), False
    except ToolError as e:
        return {"ошибка": str(e)}, True
    except Exception as e:                         # сбой реализации тоже идёт модели текстом
        return {"ошибка": f"{type(e).__name__}: {str(e)[:200]}"}, True


def tool_result(structured, is_error):
    """Результат tools/call: текст для модели и структурированные данные по outputSchema."""
    text = json.dumps(structured, ensure_ascii=False)
    res = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if not is_error:
        res["structuredContent"] = structured
    return res


RESOURCES = [{"uri": "audio://graph/schema", "name": "Схема каталога", "mimeType": "text/plain"}]
RESOURCE_TEMPLATES = [{"uriTemplate": "audio://record/{id}", "name": "Запись каталога"}]
PROMPTS = [{"name": "audio_question", "description": "Вопрос о звуковой аппаратуре",
            "arguments": [{"name": "question", "required": True}]}]


def read_resource(uri):
    if uri == RESOURCES[0]["uri"]:
        return {"uri": uri, "mimeType": "text/plain",
                "text": f"PREFIX a: <{A}>\nТроек: {len(GRAPH)}\n{VOCAB}"}
    if uri.startswith("audio://record/"):
        row = full_record(uri.removeprefix("audio://record/"))
        return {"uri": uri, "mimeType": "application/json",
                "text": json.dumps(row, ensure_ascii=False, indent=2, default=str)}
    raise KeyError(uri)


def get_prompt(name, arguments):
    if name != PROMPTS[0]["name"]:
        raise KeyError(name)
    if not arguments or not arguments.get("question"):
        raise ValueError("Укажи question")
    return {"messages": [{"role": "user", "content": {
        "type": "text", "text": INSTRUCTIONS + "\n" + arguments["question"]}}]}
