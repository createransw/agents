#!/usr/bin/env python3
"""Клиент MCP лекции 11 на стандартной библиотеке Python 3.8+: транспорты stdio и HTTP, оба поколения протокола.

    python3 mcp_client.py -- python3 kg_server.py              показать обмен с сервером по stdio
    python3 mcp_client.py --url http://127.0.0.1:8765/mcp      то же по HTTP

Подключение по правилам редакции 2026-07-28 (раздел stdio: Backward Compatibility):
  1. проба server/discover с предпочтительной современной версией в _meta;
  2. DiscoverResult — сервер современный, дальше каждый запрос несёт версию и возможности клиента в _meta;
  3. ошибка -32022 — сервер современный, но версия другая: выбирается версия из списка supported;
  4. любая другая ошибка или молчание — сервер прежнего поколения: рукопожатие initialize и
     notifications/initialized, дальше запросы без _meta.
Клиент записывает весь обмен (transcript) и время каждого запроса: это материал для блокнота и опыта Е1.
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request

PREFERRED = "2026-07-28"
LEGACY_PREFERRED = "2025-11-25"
META = "io.modelcontextprotocol/"
CLIENT_INFO = {"name": "kurs-host-l11", "version": "1.0"}


class MCPError(RuntimeError):
    def __init__(self, error):
        super().__init__(f"{error.get('code')}: {error.get('message')}")
        self.error = error


class _Base:
    def __init__(self, show=False, timeout=60.0):
        self.show, self.timeout = show, timeout
        self.next_id = 0
        self.version, self.modern = None, None
        self.server_info, self.capabilities, self.instructions = {}, {}, ""
        self.transcript = []                         # (направление, сообщение)
        self.timings = []                            # (метод, секунд)

    # ---------------------------------------------------------------- сообщения
    def _meta(self):
        return {META + "protocolVersion": self.version, META + "clientInfo": CLIENT_INFO,
                META + "clientCapabilities": {}}

    def _note(self, direction, msg):
        self.transcript.append((direction, msg))
        if self.show:
            print(direction, json.dumps(msg, ensure_ascii=False)[:600])

    def request(self, method, params=None, meta=True, raw=False):
        self.next_id += 1
        params = dict(params or {})
        if meta and self.modern:
            params["_meta"] = dict(self._meta(), **params.get("_meta", {}))
        msg = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params:
            msg["params"] = params
        t0 = time.perf_counter()
        reply = self._exchange(msg)
        self.timings.append((method, time.perf_counter() - t0))
        if raw:
            return reply
        if reply is None:
            raise MCPError({"code": None, "message": "нет ответа"})
        if "error" in reply:
            raise MCPError(reply["error"])
        return reply["result"]

    def notify(self, method, params=None):
        msg = {"jsonrpc": "2.0", "method": method}
        if params:
            msg["params"] = params
        self._send_only(msg)

    # ---------------------------------------------------------------- подключение
    def connect(self, prefer=PREFERRED):
        """Проба server/discover и при необходимости переход к initialize. Возвращает выбранную версию."""
        self.version, self.modern = prefer, True
        reply = self.request("server/discover", raw=True)
        if reply and "result" in reply:
            r = reply["result"]
            sup = r.get("supportedVersions") or []
            self.version = prefer if prefer in sup else next((v for v in sup if v >= "2026-07-28"), None)
            if self.version:
                self.server_info = (r.get("_meta") or {}).get(META + "serverInfo", {})
                self.capabilities, self.instructions = r.get("capabilities", {}), r.get("instructions", "")
                return self.version
        elif reply and (reply.get("error") or {}).get("code") == -32022:
            sup = ((reply["error"].get("data") or {}).get("supported")) or []
            modern = [v for v in sup if v >= "2026-07-28"]
            if modern:
                self.version = modern[0]
                return self.connect(self.version)
        # прежнее поколение: рукопожатие
        self.modern = False
        r = self.request("initialize", {"protocolVersion": LEGACY_PREFERRED, "capabilities": {},
                                        "clientInfo": CLIENT_INFO}, meta=False)
        self.version = r.get("protocolVersion")
        self.server_info, self.capabilities = r.get("serverInfo", {}), r.get("capabilities", {})
        self.instructions = r.get("instructions", "")
        self.notify("notifications/initialized")
        return self.version

    # ---------------------------------------------------------------- методы протокола
    def _all(self, method, key):
        out, cursor = [], None
        while True:
            r = self.request(method, {"cursor": cursor} if cursor else None)
            out += r.get(key, [])
            cursor = r.get("nextCursor")
            if not cursor:
                return out

    def list_tools(self):
        return self._all("tools/list", "tools")

    def call_tool(self, name, arguments):
        return self.request("tools/call", {"name": name, "arguments": arguments})

    def list_resources(self):
        return self._all("resources/list", "resources")

    def list_resource_templates(self):
        return self._all("resources/templates/list", "resourceTemplates")

    def read_resource(self, uri):
        return self.request("resources/read", {"uri": uri})

    def list_prompts(self):
        return self._all("prompts/list", "prompts")

    def get_prompt(self, name, arguments):
        return self.request("prompts/get", {"name": name, "arguments": arguments})


class StdioClient(_Base):
    """Сервер запускается дочерним процессом; сообщения — строки JSON в его stdin и stdout, журнал — в stderr."""

    def __init__(self, cmd, show=False, timeout=60.0, cwd=None, env=None, stderr=None):
        super().__init__(show, timeout)
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=stderr if stderr is not None else subprocess.DEVNULL,
                                     cwd=cwd, env=env, text=True, encoding="utf-8", bufsize=1)
        self.lines = queue.Queue()
        self.junk = []                               # строки stdout, которые не являются JSON
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def _send_only(self, msg):
        self._note("→", msg)
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def _exchange(self, msg):
        self._send_only(msg)
        deadline = time.time() + self.timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.01, deadline - time.time()))
            except queue.Empty:
                return None
            if line is None:
                return None
            line = line.strip()
            if not line:
                continue
            try:
                reply = json.loads(line)
            except ValueError:
                self.junk.append(line)
                continue
            self._note("←", reply)
            if reply.get("id") == msg["id"]:
                return reply

    def close(self):
        """Завершение по правилам stdio: закрыть stdin, подождать, затем SIGTERM и SIGKILL."""
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()


class HttpClient(_Base):
    """Потоковый HTTP: каждый запрос — POST на одну конечную точку, ответ одним JSON."""

    def __init__(self, url, show=False, timeout=60.0, origin=None):
        super().__init__(show, timeout)
        self.url, self.origin, self.session = url, origin, None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # локальный сервер без прокси

    def _post(self, msg):
        data = json.dumps(msg, ensure_ascii=False).encode("utf-8")
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if "method" in msg:
            h["Mcp-Method"] = msg["method"]
        if self.modern and self.version:
            h["MCP-Protocol-Version"] = self.version
        if self.session:
            h["Mcp-Session-Id"] = self.session
        if self.origin:
            h["Origin"] = self.origin
        req = urllib.request.Request(self.url, data=data, headers=h, method="POST")
        try:
            r = self.opener.open(req, timeout=self.timeout)
            status, headers, body = r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            status, headers, body = e.code, e.headers, e.read()
        if headers.get("Mcp-Session-Id"):
            self.session = headers["Mcp-Session-Id"]
        self.last_status = status
        if not body:
            return None
        text = body.decode("utf-8")
        if "text/event-stream" in (headers.get("Content-Type") or ""):     # ответ потоком событий SSE
            replies = [json.loads(line[5:].strip()) for line in text.splitlines()
                       if line.startswith("data:") and line[5:].strip()]
            mine = [r for r in replies if r.get("id") == msg.get("id")]
            return (mine or replies or [None])[-1]
        try:
            return json.loads(text)
        except ValueError:
            return {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": status, "message": text[:200]}}

    def _send_only(self, msg):
        self._note("→", msg)
        self._post(msg)

    def _exchange(self, msg):
        self._note("→", msg)
        reply = self._post(msg)
        if reply is not None:
            self._note("←", reply)
        return reply

    def close(self):
        pass


def main():
    args = sys.argv[1:]
    if args[:1] == ["--url"]:
        c = HttpClient(args[1], show=True)
    else:
        if args[:1] == ["--"]:
            args = args[1:]
        c = StdioClient(args or [sys.executable, os.path.join(os.path.dirname(__file__), "kg_server.py")], show=True)
    v = c.connect()
    print(f"\nверсия {v}, поколение {'современное' if c.modern else 'прежнее'}, сервер {c.server_info}")
    tools = c.list_tools()
    print("инструменты:", ", ".join(t["name"] for t in tools))
    r = c.call_tool("search", {"query": "срок рецензирования", "k": 3})
    print("результат:", json.dumps(r.get("structuredContent") or r["content"][0]["text"], ensure_ascii=False)[:300])
    c.close()


if __name__ == "__main__":
    main()
