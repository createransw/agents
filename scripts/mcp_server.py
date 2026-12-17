#!/usr/bin/env python3
"""Сервер MCP с инструментами практикума 2: стандартная библиотека Python 3.8+, транспорт stdio.

    python3 mcp_server.py                    инструменты агента редактора
    python3 mcp_server.py --domain onegin    инструменты агента «Онегина»

Подключение к Goose:  goose session --no-profile --with-extension "kurs:python3 /полный/путь/mcp_server.py"
Проверка без клиента: python3 mcp_probe.py (запускает сервер и печатает обмен сообщениями)

Протокол: JSON-RPC 2.0, одно сообщение на строку, рукопожатие initialize (ревизии с 2024-11-05 по 2025-11-25).
Запрос server/discover ревизии 2026-07-28 получает ответ «метод не найден», и клиент переходит к initialize:
так проверено с Goose 1.50.0 и с клиентом SDK mcp 2.3.0 (tests/test_practice2.py --goose).
Методы tools/list, tools/call, ping; resources/list, resources/templates/list и prompts/list возвращают пустые списки.
Инструменты те же, что у ask.py, и verify_answer: сервер ведёт протокол своих вызовов и по нему сверяет ссылки ответа.
Всё, что инструменты и библиотеки печатают, уходит в stderr: stdout принадлежит протоколу.
"""
import argparse
import importlib
import json
import os
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
LEGACY = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"]
SERVER_INFO = {"name": "kurs-practice2", "version": "1.0"}
CAPABILITIES = {"tools": {"listChanged": False}}
INSTRUCTIONS = ("Инструменты курса «От интеллектуального поиска к интеллектуальным агентам». Сначала вызывай инструменты, "
                "ссылки ставь в квадратных скобках, ответ перед отправкой сверяй через verify_answer.")


def log(*args):
    print("[kurs]", time.strftime("%H:%M:%S"), *args, file=sys.stderr, flush=True)


class Server:
    def __init__(self, domain):
        from verify import Session, VERIFY_TOOL
        self.dom = importlib.import_module({"editor": "tools_editor", "onegin": "tools_onegin"}[domain])
        self.session = Session(self.dom)
        self.impl = self.session.wrap()
        self.tools = [{"name": t["function"]["name"], "description": t["function"]["description"],
                       "inputSchema": t["function"]["parameters"]} for t in self.dom.TOOLS + [VERIFY_TOOL]]
        log(f"агент {domain}: инструментов {len(self.tools)}")

    def call(self, name, args):
        t0 = time.time()
        try:
            result = self.impl[name](**args)
            error = isinstance(result, dict) and "ошибка" in result
        except Exception as e:                       # ошибка инструмента идёт модели текстом, сервер работает дальше
            result, error = {"ошибка": f"{type(e).__name__}: {e}"}, True
        text = json.dumps(result, ensure_ascii=False)
        log(f"tools/call {name} {json.dumps(args, ensure_ascii=False)[:120]} → {len(text)} знаков за {time.time() - t0:.1f} с")
        return {"content": [{"type": "text", "text": text}], "isError": error}

    def handle(self, msg):
        method, params = msg.get("method"), msg.get("params") or {}
        if method == "initialize":
            asked = params.get("protocolVersion")
            log("initialize, клиент:", (params.get("clientInfo") or {}).get("name"), asked)
            return {"result": {"protocolVersion": asked if asked in LEGACY else LEGACY[-1],
                               "capabilities": CAPABILITIES, "serverInfo": SERVER_INFO, "instructions": INSTRUCTIONS}}
        if method == "ping":
            return {"result": {}}
        if method == "tools/list":
            return {"result": {"tools": self.tools}}
        if method == "tools/call":
            name = params.get("name")
            if name not in self.impl:
                return {"error": {"code": -32602, "message": f"Unknown tool: {name}"}}
            return {"result": self.call(name, params.get("arguments") or {})}
        if method in ("resources/list", "resources/templates/list", "prompts/list"):
            key = {"resources/list": "resources", "resources/templates/list": "resourceTemplates",
                   "prompts/list": "prompts"}[method]
            return {"result": {key: []}}
        return {"error": {"code": -32601, "message": f"Method not found: {method}"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", choices=["editor", "onegin"], default=os.environ.get("KURS_DOMAIN", "editor"))
    a = ap.parse_args()
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8")   # канал протокола: исходный stdout
    os.dup2(2, 1)                                         # остальной вывод процесса, включая Java, идёт в stderr
    sys.stdout = sys.stderr
    sys.path.insert(0, str(HERE))
    server = Server(a.domain)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            proto.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}) + "\n")
            proto.flush()
            continue
        if "id" not in msg:                               # уведомление, например notifications/initialized
            log("уведомление:", msg.get("method"))
            continue
        reply = dict({"jsonrpc": "2.0", "id": msg["id"]}, **server.handle(msg))
        proto.write(json.dumps(reply, ensure_ascii=False) + "\n")
        proto.flush()


if __name__ == "__main__":
    main()
