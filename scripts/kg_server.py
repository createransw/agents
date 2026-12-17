#!/usr/bin/env python3
"""Сервер MCP лекции 11 над графом знаний редактора: стандартная библиотека Python 3.8+.

    python3 kg_server.py                       транспорт stdio
    python3 kg_server.py --http 8765           потоковый HTTP на 127.0.0.1:8765, конечная точка /mcp

Оба поколения протокола.
  Современное (2026-07-28): запросы без состояния, версия и возможности клиента в _meta каждого запроса,
    обязательный server/discover, resultType в каждом результате, ошибка версии -32022.
  Прежнее (2024-11-05 … 2025-11-25): рукопожатие initialize с согласованием версии, ping.
Поля ответа подстраиваются под версию клиента: outputSchema и structuredContent появились в 2025-06-18,
annotations и title — в 2025-03-26 и 2025-06-18; более старому клиенту они не отправляются.

Возможности: tools (5 инструментов из kg_tools.py), resources (2 ресурса и шаблон kurs://record/{id}),
prompts (editor_question). Пакеты JSON-RPC отклоняются: их убрала редакция 2025-06-18.
HTTP: только 127.0.0.1; чужой заголовок Origin даёт 403; заголовок Mcp-Method должен совпадать с методом в теле,
MCP-Protocol-Version — с версией в _meta (иначе 400 и ошибка -32020).
Всё, что печатают библиотеки, уходит в stderr: stdout принадлежит протоколу.
"""
import argparse
import json
import os
import sys
import threading
import time

MODERN = ["2026-07-28"]
LEGACY = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]
SUPPORTED = MODERN + LEGACY
META = "io.modelcontextprotocol/"
ALLOWED_ORIGINS = {"http://localhost", "http://127.0.0.1"}
TTL_MS = 600000


def log(*args):
    print("[mcp]", time.strftime("%H:%M:%S"), *args, file=sys.stderr, flush=True)


def err(code, message, data=None):
    e = {"code": code, "message": message}
    if data is not None:
        e["data"] = data
    return {"error": e}


def at_least(version, ref):
    return version >= ref                          # даты в формате ГГГГ-ММ-ДД сравниваются как строки


class Server:
    """Обработка одного сообщения JSON-RPC. Состояние прежнего поколения хранится на соединение (Conn)."""

    def __init__(self, module="kg_tools"):
        import importlib
        kg_tools = importlib.import_module(module)
        self.k = kg_tools
        self.info = {"name": kg_tools.SERVER_NAME, "version": kg_tools.SERVER_VERSION}
        self.capabilities = {"tools": {"listChanged": False}, "resources": {"subscribe": False, "listChanged": False},
                             "prompts": {"listChanged": False}}
        self.capabilities = {key: val for key, val in self.capabilities.items()
                             if key == "tools" or getattr(kg_tools, key.upper(), None)}
        log(f"{kg_tools.SERVER_NAME}: инструментов {len(kg_tools.TOOLS)}, ресурсов {len(kg_tools.RESOURCES)}, "
            f"шаблонов ресурсов {len(kg_tools.RESOURCE_TEMPLATES)}, шаблонов запросов {len(kg_tools.PROMPTS)}")

    # ---------------------------------------------------------------- версии
    def version_of(self, msg, conn):
        """Версия запроса: из _meta (современное поколение) или из рукопожатия соединения (прежнее)."""
        meta = (msg.get("params") or {}).get("_meta") or {}
        v = meta.get(META + "protocolVersion")
        if v is not None:
            return v, True
        return conn.get("version"), False

    def shape_tool(self, t, v):
        t = dict(t)
        if not at_least(v, "2025-06-18"):
            t.pop("outputSchema", None)
            t.pop("title", None)
        if not at_least(v, "2025-03-26"):
            t.pop("annotations", None)
        return t

    def done(self, result, v, modern, cacheable=False):
        """Результат с полями своего поколения: resultType, serverInfo в _meta, подсказки для кэша."""
        if modern:
            result = dict(result, resultType="complete")
            result.setdefault("_meta", {})[META + "serverInfo"] = self.info
            if cacheable:
                result.update(ttlMs=TTL_MS, cacheScope="public")
        return {"result": result}

    # ---------------------------------------------------------------- обработка
    def handle(self, msg, conn):
        method, params = msg.get("method"), msg.get("params") or {}
        if method == "server/discover":
            return self.done({"supportedVersions": SUPPORTED, "capabilities": self.capabilities,
                              "instructions": self.k.INSTRUCTIONS}, MODERN[0], True, cacheable=True)
        if method == "initialize":
            asked = params.get("protocolVersion")
            v = asked if asked in LEGACY else LEGACY[0]
            conn["version"] = v
            log("initialize, клиент:", (params.get("clientInfo") or {}).get("name"), asked, "→", v)
            return {"result": {"protocolVersion": v, "capabilities": self.capabilities, "serverInfo": self.info,
                               "instructions": self.k.INSTRUCTIONS}}
        v, modern = self.version_of(msg, conn)
        if modern and v not in MODERN:
            if v in LEGACY:
                return err(-32022, "Unsupported protocol version",
                           {"supported": SUPPORTED, "requested": v, "hint": "версии до 2026-07-28 требуют initialize"})
            return err(-32022, "Unsupported protocol version", {"supported": SUPPORTED, "requested": v})
        if v is None:                                  # ни _meta, ни рукопожатия
            return err(-32600, "Нет версии протокола: передайте _meta.io.modelcontextprotocol/protocolVersion "
                               "или начните с initialize")
        if modern and not isinstance((params.get("_meta") or {}).get(META + "clientCapabilities"), dict):
            return err(-32602, "Нет _meta.io.modelcontextprotocol/clientCapabilities")
        if method == "ping":
            return {"result": {}} if not modern else err(-32601, "Method not found: ping (удалён в 2026-07-28)")
        if method == "tools/list":
            tools = self.k.list_tools() if hasattr(self.k, "list_tools") else self.k.TOOLS
            return self.done({"tools": [self.shape_tool(t, v) for t in tools]}, v, modern, cacheable=True)
        if method == "tools/call":
            name = params.get("name")
            t0 = time.time()
            try:
                structured, is_error = self.k.call_tool(name, params.get("arguments") or {})
            except KeyError:
                return err(-32602, f"Unknown tool: {name}")
            res = self.k.tool_result(structured, is_error)
            if not at_least(v, "2025-06-18"):
                res.pop("structuredContent", None)
            log(f"tools/call {name} → {'ошибка' if is_error else 'ок'} за {time.time() - t0:.2f} с")
            return self.done(res, v, modern)
        if method == "resources/list":
            return self.done({"resources": self.k.RESOURCES}, v, modern, cacheable=True)
        if method == "resources/templates/list":
            return self.done({"resourceTemplates": self.k.RESOURCE_TEMPLATES}, v, modern, cacheable=True)
        if method == "resources/read":
            uri = params.get("uri")
            try:
                return self.done({"contents": [self.k.read_resource(uri)]}, v, modern, cacheable=True)
            except KeyError:
                return err(-32602 if modern else -32002, f"Resource not found: {uri}", {"uri": uri})
        if method == "prompts/list":
            return self.done({"prompts": self.k.PROMPTS}, v, modern, cacheable=True)
        if method == "prompts/get":
            try:
                return self.done(self.k.get_prompt(params.get("name"), params.get("arguments")), v, modern)
            except KeyError:
                return err(-32602, f"Unknown prompt: {params.get('name')}")
            except ValueError as e:
                return err(-32602, str(e))
        return err(-32601, f"Method not found: {method}")

    def process(self, line, conn):
        """Одна строка или тело HTTP → ответ (словарь) или None для уведомления."""
        try:
            msg = json.loads(line)
        except ValueError:
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        if isinstance(msg, list):
            return {"jsonrpc": "2.0", "id": None,
                    "error": {"code": -32600, "message": "Пакеты JSON-RPC не поддерживаются с 2025-06-18"}}
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
        if "id" not in msg:
            log("уведомление:", msg.get("method"))
            return None
        try:
            out = self.handle(msg, conn)
        except Exception as e:                         # сбой сервера не роняет соединение
            log("сбой:", type(e).__name__, e)
            out = err(-32603, f"Internal error: {type(e).__name__}")
        return dict({"jsonrpc": "2.0", "id": msg["id"]}, **out)


# ---------------------------------------------------------------- транспорт stdio
def serve_stdio(server):
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8")   # канал протокола: исходный stdout
    os.dup2(2, 1)                                         # остальной вывод процесса, включая Java, идёт в stderr
    sys.stdout = sys.stderr
    conn = {}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        reply = server.process(line, conn)
        if reply is not None:
            proto.write(json.dumps(reply, ensure_ascii=False) + "\n")
            proto.flush()


# ---------------------------------------------------------------- транспорт потоковый HTTP (ответ одним JSON)
def serve_http(server, port):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    lock = threading.Lock()
    legacy_sessions = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            log("http", fmt % args)

        def reply(self, code, body=None, headers=None):
            data = b"" if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            if body is not None:
                self.send_header("Content-Type", "application/json")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(405, None, {"Allow": "POST"})       # поток GET удалён в 2026-07-28

        def do_POST(self):
            origin = self.headers.get("Origin")
            if origin and origin.rstrip("/").rsplit(":", 1)[0] not in ALLOWED_ORIGINS:
                log("отказ: Origin", origin)
                return self.reply(403, {"jsonrpc": "2.0", "id": None,
                                        "error": {"code": -32600, "message": "Forbidden origin"}})
            if self.path.split("?")[0] != "/mcp":
                return self.reply(404)
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode("utf-8")
            try:
                msg = json.loads(raw)
            except ValueError:
                msg = None
            if isinstance(msg, dict) and "id" in msg:
                meta = (msg.get("params") or {}).get("_meta") or {}
                v = meta.get(META + "protocolVersion")
                if v in MODERN:
                    hm, hv = self.headers.get("Mcp-Method"), self.headers.get("MCP-Protocol-Version")
                    if hm != msg.get("method") or (hv and hv != v):
                        return self.reply(400, {"jsonrpc": "2.0", "id": msg["id"], "error": {
                            "code": -32020, "message": "Header mismatch",
                            "data": {"Mcp-Method": hm, "method": msg.get("method"), "MCP-Protocol-Version": hv}}})
            sid = self.headers.get("Mcp-Session-Id")
            with lock:
                conn = legacy_sessions.setdefault(sid, {}) if sid else {}
            out = server.process(raw, conn)
            headers = {}
            if isinstance(msg, dict) and msg.get("method") == "initialize" and "result" in (out or {}):
                sid = os.urandom(8).hex()
                with lock:
                    legacy_sessions[sid] = conn
                headers["Mcp-Session-Id"] = sid
            if out is None:
                return self.reply(202)
            self.reply(200, out, headers)

    httpd = ThreadingHTTPServer(("127.0.0.1", port), H)
    log(f"потоковый HTTP: http://127.0.0.1:{port}/mcp")
    httpd.serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", type=int, metavar="PORT", help="запустить потоковый HTTP вместо stdio")
    ap.add_argument("--module", default="kg_tools", help="модуль с инструментами (по умолчанию kg_tools)")
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    if a.http:
        serve_http(Server(a.module), a.http)
    else:
        saved = os.dup(1)                                 # на время загрузки данных stdout закрыт для печати
        os.dup2(2, 1)
        server = Server(a.module)
        os.dup2(saved, 1)
        os.close(saved)
        serve_stdio(server)


if __name__ == "__main__":
    main()
