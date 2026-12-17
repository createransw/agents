#!/usr/bin/env python3
"""Верификатор ответа агента: проверки снаружи модели (лекции 3 и 7).

check(answer, results, dom) — общая часть для приложения ask.py и для сервера MCP:
  ссылки      каждый номер в квадратных скобках встретился в результатах инструментов этого сеанса (лекция 7, check_citations);
  решение     для агента редактора: строка «Готовы к решению: …» совпадает с ready_articles за вычетом статей
              с нарушениями validate_data (лекция 3: критерий приёмки записан формой);
  атрибуция   сколько предложений со ссылкой имеют не меньше 60 процентов своих основ в источниках ссылок (лекция 7),
              только для сведения, на итог проверки не влияет.
results — список троек (имя инструмента, аргументы JSON, текст результата JSON).
dom — модуль предметной области: ids_in(text), source_text(id), check_domain(answer, results) или None.

Session ведёт протокол вызовов одного сеанса. По нему работает инструмент verify_answer: модель может проверить
свой ответ до отправки, а приложение после ответа проверяет его ещё раз по всему протоколу.
"""
import json
import re

from search_bm25 import Pipeline

PIPE = Pipeline()
BRACKETS = re.compile(r"\[([^\[\]\n]{1,160})\]")
REFUSAL = re.compile(r"(в данных|в строфах|в записях|в результатах инструментов)\s+ответа\s+нет", re.I)
SUPPORT = 0.6
SKIP = {"verify_answer"}                 # результаты проверки не служат источником ссылок


def results_from_messages(messages):
    """Тройки (инструмент, аргументы, результат) из протокола run_agent."""
    names, out = {}, []
    for m in messages:
        for tc in m.get("tool_calls") or []:
            names[tc["id"]] = (tc["function"]["name"], tc["function"].get("arguments") or "{}")
        if m.get("role") == "tool":
            name, args = names.get(m.get("tool_call_id"), ("?", "{}"))
            if name not in SKIP:
                out.append((name, args, m.get("content") or ""))
    return out


def final_answer(messages):
    for m in reversed(messages):
        if m.get("role") == "assistant" and not m.get("tool_calls"):
            return m.get("content") or ""
    return ""


def cited(answer, dom):
    """Номера в квадратных скобках по порядку первого появления: [R66], [P5], [R65, R61], [4.XII]."""
    out = []
    for grp in BRACKETS.findall(answer or ""):
        for x in dom.ids_in(grp):
            if x not in out:
                out.append(x)
    return out


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if s.strip()]


def attribution(answer, results, dom):
    """Предложение со ссылкой обосновано, если не меньше 60 % его основ есть в источниках его ссылок."""
    total = supported = 0
    for s in sentences(answer):
        ids = cited(s, dom)
        if not ids:
            continue
        words = set(PIPE(BRACKETS.sub(" ", s)))
        if not words:
            continue
        total += 1
        src = " ".join([dom.source_text(i) for i in ids] + [t for _, _, t in results if any(i in dom.ids_in(t) for i in ids)])
        if len(words & set(PIPE(src))) / len(words) >= SUPPORT:
            supported += 1
    return {"предложений со ссылкой": total, "обоснованы источником": supported}


def check(answer, results, dom):
    """Вердикт по ответу и протоколу вызовов: «принят», «отклонён» или «отказ»."""
    c = cited(answer, dom)
    if REFUSAL.search(answer or "") and not c:
        return {"итог": "отказ", "ссылки": [], "замечания": ["агент сообщил, что в данных ответа нет"]}
    seen = set()
    for _, _, text in results:
        seen |= set(dom.ids_in(text))
    ok = [x for x in c if x in seen]
    bad = [x for x in c if x not in seen]
    notes = []
    if not c:
        notes.append("в ответе нет ни одной ссылки в квадратных скобках")
    if bad:
        notes.append("ссылки не встретились в результатах инструментов: " + ", ".join(bad))
    domain = dom.check_domain(answer, results) if hasattr(dom, "check_domain") else None
    if domain and domain["итог"] != "принят":
        notes.append(domain.get("причина") or ("решение о статьях расходится с инструментами: лишние "
                                               + (", ".join(domain["лишние"]) or "нет") + ", пропущены "
                                               + (", ".join(domain["пропущены"]) or "нет")))
    verdict = "принят" if c and not bad and (domain is None or domain["итог"] == "принят") else "отклонён"
    out = {"итог": verdict, "ссылки": c, "подтверждены протоколом": ok, "нет в протоколе": bad}
    if domain:
        out["решение"] = domain
    out["атрибуция"] = attribution(answer, results, dom)
    out["замечания"] = notes
    return out


def verify(messages, dom):
    """Проверка всего протокола run_agent приложением после ответа модели."""
    return check(final_answer(messages), results_from_messages(messages), dom)


VERIFY_TOOL = {"type": "function", "function": {
    "name": "verify_answer",
    "description": ("Проверка ответа перед отправкой: каждый номер в квадратных скобках должен встретиться в результатах "
                    "инструментов этого сеанса, для вопроса о готовности статей строка «Готовы к решению: …» сверяется "
                    "с ready_articles и validate_data. Передай полный текст ответа и исправь ответ по замечаниям."),
    "parameters": {"type": "object", "properties": {"answer": {"type": "string", "description": "полный текст ответа"}},
                   "required": ["answer"]}}}


class Session:
    """Протокол вызовов одного сеанса. Его ведёт приложение ask.py или сервер MCP."""

    def __init__(self, dom):
        self.dom, self.results = dom, []

    def call(self, name, args):
        result = self.dom.IMPL[name](**args)
        self.results.append((name, json.dumps(args, ensure_ascii=False), json.dumps(result, ensure_ascii=False)))
        return result

    def wrap(self):
        """Словарь инструментов для run_agent: каждый вызов пишется в протокол, плюс verify_answer."""
        impl = {n: (lambda n: lambda **kw: self.call(n, kw))(n) for n in self.dom.IMPL}
        impl["verify_answer"] = self.verify_answer
        return impl

    def verify_answer(self, answer: str):
        return check(answer, self.results, self.dom)
