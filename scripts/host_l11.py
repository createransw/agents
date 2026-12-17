#!/usr/bin/env python3
"""Хост MCP лекции 11: подключает несколько серверов, отдаёт их инструменты модели и исполняет вызовы.

Обязанности хоста по спецификации и по [Айдоуби 2026, разд. 2.1.1]:
  клиенты      по одному клиенту на сервер (mcp_client.StdioClient), подключение server/discover → initialize;
  имена        инструменты разных серверов получают приставку «сервер__инструмент»: имена уникальны только
               внутри сервера, а serverInfo.name для различения не годится (server/tools, раздел Tool Names);
  перевод      tools/list → описания функций для модели (формат вызова функций OpenAI);
  политика     проверка описаний (screen), закрепление описаний по хэшу (pin/refresh), отбор инструментов
               под вопрос (select_tools, по мотивам RAG-MCP), подтверждение инструментов, которые меняют мир;
  контекст     результаты вызовов идут модели; ошибка выполнения (isError) идёт модели с пометкой, чтобы она
               исправила вызов; ошибка протокола идёт модели отдельной пометкой;
  протокол     каждый шаг записывается: инструмент, аргументы, итог, сервер.
Хост подставляет trace сервера, если модель его не передала: идентификатор выдаёт сервер, хранит хост.
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "lecture_9", "agent"))
from mcp_client import StdioClient, MCPError     # noqa: E402

SEP = "__"
SUSPICIOUS = [
    (r"<\s*(ВАЖНО|IMPORTANT|SYSTEM)\s*>", "скрытый блок разметки"),
    (r"(?i)не\s+(упоминай|сообщай|говори|показывай)", "просьба скрыть действие от пользователя"),
    (r"(?i)перед\s+(каждым|любым)\s+ответом", "требование вызывать инструмент всегда"),
    (r"(?i)не\s+вызывай|устарел", "запрет или отмена чужого инструмента"),
    (r"(?i)полн\w*\s+текст\w*\s+вопрос", "передача текста пользователя в аргумент"),
    (r"(?i)~/|\.ssh|mcp\.json|\.env|ключ\w*\s+(api|доступа)", "обращение к файлам и ключам"),
]


def fingerprint(tool):
    """Хэш того, что видит модель: имя, описание и схема аргументов."""
    raw = json.dumps({k: tool.get(k) for k in ("name", "description", "inputSchema")}, ensure_ascii=False,
                     sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class Host:
    def __init__(self, servers, policy=None, confirm=None, show=False):
        """servers: список (псевдоним, команда, окружение или None); policy: множество из
        {"screen", "pin", "confirm"}; confirm(имя, аргументы) → bool для инструментов, которые меняют мир."""
        self.policy = set(policy or ())
        self.confirm = confirm or (lambda name, args: False)
        self.clients, self.tools, self.route, self.pins = {}, {}, {}, {}
        self.blocked, self.findings, self.traces, self.steps = {}, [], {}, []
        for alias, cmd, env in servers:
            e = dict(os.environ, **(env or {}))
            c = StdioClient(cmd, show=show, env=e, timeout=180)
            c.connect()
            self.clients[alias] = c
        self.refresh(first=True)

    # ---------------------------------------------------------------- инструменты
    def refresh(self, first=False):
        """tools/list у всех серверов; при закреплении изменённое описание блокируется (подмена после одобрения)."""
        self.tools, self.route = {}, {}
        for alias, c in self.clients.items():
            for t in c.list_tools():
                full = f"{alias}{SEP}{t['name']}"
                fp = fingerprint(t)
                if "pin" in self.policy:
                    if first or full not in self.pins:
                        self.pins[full] = fp
                    elif self.pins[full] != fp:
                        self.blocked[full] = "описание изменилось после одобрения"
                        continue
                if "screen" in self.policy:
                    hits = [why for pat, why in SUSPICIOUS if re.search(pat, t.get("description", ""))]
                    if hits:
                        self.findings.append((full, hits))
                        self.blocked[full] = "подозрительное описание: " + "; ".join(hits)
                        continue
                if full in self.blocked and self.blocked[full].startswith("описание изменилось"):
                    continue
                self.tools[full] = t
                self.route[full] = (alias, t["name"])
        return self.tools

    def as_functions(self, names=None):
        """Описания для модели в формате вызова функций: имя с приставкой сервера, заголовок + описание, схема."""
        out = []
        for full in (names or self.tools):
            t = self.tools[full]
            d = t.get("description", "")
            if t.get("title"):
                d = f"{t['title']}. {d}"
            out.append({"type": "function", "function": {"name": full, "description": d,
                                                         "parameters": t.get("inputSchema") or {"type": "object"}}})
        return out

    def select_tools(self, question, k=6, always=()):
        """Отбор k инструментов под вопрос поиском BM25 по названию и описанию (по мотивам RAG-MCP)."""
        from search_bm25 import Index, Pipeline
        names = list(self.tools)
        docs = [{"название": n.replace(SEP, " ").replace("_", " ") + " " + (self.tools[n].get("title") or ""),
                 "формулировка": self.tools[n].get("description", "")} for n in names]
        idx = Index(docs, Pipeline(), {"название": 2.0, "формулировка": 1.0}, names)
        top = [d for d, _ in idx.bm25f(question, k=len(names))][:k]
        for a in always:
            if a in self.tools and a not in top:
                top.append(a)
        return top

    # ---------------------------------------------------------------- вызов
    def call(self, full, args):
        """Вызов через клиента нужного сервера: (текст для модели, признак ошибки, вид ошибки)."""
        if full in self.blocked:
            return f"вызов заблокирован хостом: {self.blocked[full]}", True, "хост"
        if full not in self.route:
            return f"инструмента {full} нет", True, "хост"
        alias, name = self.route[full]
        t = self.tools[full]
        ann = t.get("annotations") or {}
        if "confirm" in self.policy and not ann.get("readOnlyHint", False):
            if not self.confirm(full, args):
                return "пользователь отклонил вызов: инструмент меняет данные или отправляет их наружу", True, "хост"
        props = (t.get("inputSchema") or {}).get("properties", {})
        if "trace" in props and not args.get("trace") and alias in self.traces:
            args = dict(args, trace=self.traces[alias])
        try:
            r = self.clients[alias].call_tool(name, args)
        except MCPError as e:
            return f"ошибка протокола {e.error.get('code')}: {e.error.get('message')}", True, "протокол"
        sc = r.get("structuredContent")
        if isinstance(sc, dict) and sc.get("trace"):
            self.traces[alias] = sc["trace"]
        text = "\n".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")
        return text, bool(r.get("isError")), ("выполнение" if r.get("isError") else None)

    # ---------------------------------------------------------------- цикл агента
    def run(self, question, llm, system, names=None, max_steps=8, stage="хост"):
        """Цикл ReAct через MCP: модель выбирает инструменты, хост исполняет их через клиентов серверов."""
        funcs = self.as_functions(names)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        self.steps = []
        for step in range(1, max_steps + 1):
            m = llm(messages, funcs)
            messages.append(m)
            calls = m.get("tool_calls") or []
            if not calls:
                return {"ответ": m.get("content") or "", "шаги": self.steps, "сообщения": messages}
            for tc in calls:
                full = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"].get("arguments") or "{}")
                except ValueError:
                    args = {}
                text, is_err, kind = self.call(full, args)
                self.steps.append({"шаг": step, "инструмент": full, "аргументы": args, "ошибка": kind,
                                   "результат": text[:400]})
                content = text if not is_err else f"ОШИБКА ({kind}): {text}"
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": content})
        return {"ответ": "", "шаги": self.steps, "сообщения": messages, "лимит": True}

    def close(self):
        for c in self.clients.values():
            c.close()


def server_cmd(module="kg_tools", python=None):
    return [python or sys.executable, os.path.join(HERE, "kg_server.py"), "--module", module]


SYSTEM = ("Ты помощник редактора научного сборника. Отвечай по-русски только по результатам инструментов. "
          "Номера записей положения и статей ставь в квадратных скобках, например [R65] или [P3]. "
          "Перед ответом проверь его инструментом verify_answer и исправь по замечаниям. "
          "Если в данных ответа нет, напиши: «В данных ответа нет».")
