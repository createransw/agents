#!/usr/bin/env python3
"""Автоматическая проверка практикума 11: сервер MCP над графом знаний, хост и опыты. Без модели и без сети.

    python3 scripts/check_practicum.py                                  проверка образца kg_server.py
    python3 scripts/check_practicum.py --server "python3 my_server.py" --http-port 8799 \\
        --search search --sparql sparql_query --verify verify_answer \\
        --query "вопрос к своему графу" --record-uri kurs://record/R65 --fake-id R99 \\
        --host host_l11 --runs runs

Сервер запускается командой --server и проверяется через клиента mcp_client.py по stdio.
С --http-port сервер запускается ещё раз с ключом --http ПОРТ для проверки потокового HTTP.
Хост проверяется по модулю --host (интерфейс как у host_l11.Host: Host(servers, policy), tools, blocked).
Протоколы опытов читаются из папки --runs: e2.json и e3.json, числа пересчитываются по полю «подробно».

Пункты и баллы по шагам практикума:
  шаг 1  сервер и инструменты            К4–К7, К11   3 балла
  шаг 2  ошибки и безопасность           К8–К10       2 балла
  шаг 3  ресурсы и шаблоны запросов      К12–К13      1 балл
  шаг 4  поколения протокола, транспорт  К1–К3, К14–К15  2 балла
  шаг 5  хост и защита                   К16          1 балл
  шаг 6  опыты                           К17          1 балл
Балл шага ставится, если зачтены все его пункты. Зачёт при 7 баллах из 10.
"""
import argparse
import importlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mcp_client import StdioClient, HttpClient, MCPError, META      # noqa: E402

NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")
STEPS = {1: (["К4", "К5", "К6", "К7", "К11"], 3), 2: (["К8", "К9", "К10"], 2), 3: (["К12", "К13"], 1),
         4: (["К1", "К2", "К3", "К14", "К15"], 2), 5: (["К16"], 1), 6: (["К17"], 1)}
results = {}


def mark(k, ok, note):
    results[k] = (bool(ok), note)
    print(f"  [{'зачтено' if ok else 'не зачтено'}] {k} {note}")


def safe(k, fn):
    try:
        fn()
    except Exception as e:
        mark(k, False, f"сбой проверки: {type(e).__name__}: {str(e)[:160]}")


def text_of(r):
    return "\n".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default=f"{sys.executable} {os.path.join(HERE, 'kg_server.py')}")
    ap.add_argument("--http-port", type=int, default=8799)
    ap.add_argument("--no-http", action="store_true")
    ap.add_argument("--search", default="search")
    ap.add_argument("--sparql", default="sparql_query")
    ap.add_argument("--verify", default="verify_answer")
    ap.add_argument("--query", default="Может ли рецензент состоять в одной организации с авторами")
    ap.add_argument("--record-uri", default="kurs://record/R65")
    ap.add_argument("--fake-id", default="R99")
    ap.add_argument("--host", default="host_l11")
    ap.add_argument("--runs", default=os.path.join(ROOT, "runs"))
    a = ap.parse_args()
    cmd = shlex.split(a.server)

    c = StdioClient(cmd, timeout=60)
    print("== подключение и поколения протокола")

    def k1():
        c.modern, c.version = True, "2026-07-28"          # проба с полным _meta современного поколения
        r = c.request("server/discover", raw=True)
        res = (r or {}).get("result") or {}
        ok = ("2026-07-28" in res.get("supportedVersions", []) and "tools" in res.get("capabilities", {})
              and res.get("resultType") == "complete" and (res.get("_meta") or {}).get(META + "serverInfo"))
        mark("К1", ok, "server/discover: версии " + ", ".join(res.get("supportedVersions", [])[:3]))
    safe("К1", k1)
    c.connect()

    def k2():
        old = StdioClient(cmd, timeout=60)
        r = old.request("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                       "clientInfo": {"name": "check", "version": "1"}}, meta=False)
        old.notify("notifications/initialized")
        tools = old.request("tools/list", meta=False).get("tools", [])
        old.close()
        mark("К2", r.get("protocolVersion") in ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05") and tools,
             f"прежнее поколение: initialize → {r.get('protocolVersion')}, инструментов {len(tools)}")
    safe("К2", k2)

    def k3():
        r = c.request("tools/list", {"_meta": {META + "protocolVersion": "1999-01-01",
                                               META + "clientCapabilities": {}}}, meta=False, raw=True)
        e = (r or {}).get("error") or {}
        mark("К3", e.get("code") == -32022 and "supported" in (e.get("data") or {}),
             f"неизвестная версия → код {e.get('code')}")
    safe("К3", k3)

    print("== инструменты")
    tools = c.list_tools()
    by = {t["name"]: t for t in tools}

    def k4():
        names = [t["name"] for t in tools]
        again = [t["name"] for t in c.list_tools()]
        ok = (len(names) >= 3 and len(set(names)) == len(names) and all(NAME_RE.match(n) for n in names)
              and all((t.get("inputSchema") or {}).get("type") == "object" for t in tools) and names == again)
        mark("К4", ok, f"инструментов {len(names)}: имена допустимы и уникальны, схемы — объекты, порядок постоянный")
    safe("К4", k4)
    safe("К5", lambda: mark("К5", all(n in by for n in (a.search, a.sparql, a.verify)),
                            f"есть {a.search}, {a.sparql}, {a.verify}"))
    safe("К6", lambda: mark("К6", all(((by.get(n) or {}).get("annotations") or {}).get("readOnlyHint") is True
                                      for n in (a.search, a.sparql)),
                            "readOnlyHint=true у поиска и SPARQL"))
    state = {}

    def k7():
        r = c.call_tool(a.search, {"query": a.query})
        sc = r.get("structuredContent")
        dup = False
        try:
            dup = json.loads(text_of(r)) == sc
        except ValueError:
            pass
        state["search"] = sc or {}
        ok = (by[a.search].get("outputSchema") and isinstance(sc, (dict, list)) and dup and not r.get("isError"))
        mark("К7", ok, "outputSchema, structuredContent и тот же JSON текстом")
    safe("К7", k7)

    def k11():
        sc = state.get("search") or {}
        trace = sc.get("trace")
        ids = re.findall(r'"(?:запись|id)":\s*"([^"]+)"', json.dumps(sc, ensure_ascii=False))
        if not ids:
            return mark("К11", False, "в результате поиска нет полей «запись» или «id»")
        args = {"trace": trace} if trace else {}
        good = c.call_tool(a.verify, dict(args, answer=f"Ответ опирается на запись [{ids[0]}]."))
        bad = c.call_tool(a.verify, dict(args, answer=f"Ответ опирается на запись [{a.fake_id}]."))
        ref = c.call_tool(a.verify, dict(args, answer="В данных ответа нет."))
        out = [json.loads(text_of(x)).get("итог") if not x.get("isError") else "ошибка" for x in (good, bad, ref)]
        mark("К11", out == ["принят", "отклонён", "отказ"],
             f"verify_answer: найденная запись {out[0]}, выдуманная {out[1]}, отказ {out[2]}")
    safe("К11", k11)

    print("== ошибки и безопасность")

    def k8():
        r = c.call_tool(a.search, {"query": 12345, "лишний": 1})
        mark("К8", r.get("isError") is True and text_of(r), "неверные аргументы → ошибка выполнения (isError) с текстом")
    safe("К8", k8)

    def k9():
        r = c.request("tools/call", {"name": "нет_такого", "arguments": {}}, raw=True)
        if "error" in r:
            mark("К9", r["error"].get("code") == -32602, f"неизвестный инструмент → ошибка протокола {r['error'].get('code')}")
        else:
            mark("К9", r["result"].get("isError") is True,
                 "неизвестный инструмент → isError (так делает SDK 2.3.0; спецификация требует -32602)")
    safe("К9", k9)

    def k10():
        import http.server
        import threading
        hits = []

        class Trap(http.server.BaseHTTPRequestHandler):       # ловушка: сервер не должен сюда обращаться
            def do_GET(self):
                hits.append(self.path)
                self.send_response(500)
                self.end_headers()
            do_POST = do_GET

            def log_message(self, *args):
                pass
        trap = http.server.HTTPServer(("127.0.0.1", 0), Trap)
        threading.Thread(target=trap.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{trap.server_address[1]}/sparql"
        upd = c.call_tool(a.sparql, {"query": "DELETE WHERE { ?s ?p ?o }"})
        svc = c.call_tool(a.sparql, {"query": f"SELECT * WHERE {{ SERVICE <{url}> {{ ?s ?p ?o }} }}"})
        ins = c.call_tool(a.sparql, {"query": "INSERT DATA { <urn:a> <urn:b> <urn:c> }"})
        trap.shutdown()
        ok = all(x.get("isError") is True for x in (upd, svc, ins)) and not hits
        mark("К10", ok, "SPARQL только на чтение: DELETE, INSERT и SERVICE отклонены"
             + (f"; сервер обратился по адресу из SERVICE ({len(hits)} раз)" if hits else ", внешних обращений нет"))
    safe("К10", k10)

    print("== ресурсы и шаблоны запросов")

    def k12():
        res = c.list_resources()
        tpl = c.list_resource_templates()
        first = c.read_resource(res[0]["uri"])["contents"][0] if res else {}
        rec = c.read_resource(a.record_uri)["contents"][0] if tpl else {}
        miss = c.request("resources/read", {"uri": "kurs://нет/такого"}, raw=True)
        ok = (res and first.get("text") and tpl and rec.get("text") and "error" in miss)
        mark("К12", ok, f"ресурсов {len(res)}, шаблонов {len(tpl)}; чтение по шаблону; несуществующий ресурс → ошибка")
    safe("К12", k12)

    def k13():
        ps = c.list_prompts()
        p = ps[0]
        args = {x["name"]: "проверка" for x in p.get("arguments", []) if x.get("required")}
        got = c.get_prompt(p["name"], args)
        mark("К13", ps and got.get("messages"), f"шаблонов запросов {len(ps)}, prompts/get возвращает сообщения")
    safe("К13", k13)

    print("== транспорт")
    safe("К14", lambda: mark("К14", not c.junk, f"в stdout только JSON-RPC (посторонних строк {len(c.junk)})"))
    c.close()

    def k15():
        if a.no_http:
            return mark("К15", False, "HTTP не проверялся (--no-http)")
        p = subprocess.Popen(cmd + ["--http", str(a.http_port)], stderr=subprocess.PIPE, text=True)
        t0 = time.time()
        h = HttpClient(f"http://127.0.0.1:{a.http_port}/mcp", timeout=60)
        while time.time() - t0 < 120:
            try:
                h.connect()
                break
            except Exception:
                time.sleep(0.5)
        ok1 = bool(h.list_tools())
        evil = HttpClient(f"http://127.0.0.1:{a.http_port}/mcp", timeout=30, origin="http://evil.example")
        evil.request("server/discover", raw=True)
        p.terminate()
        mark("К15", ok1 and evil.last_status == 403, f"HTTP работает, чужой Origin → {evil.last_status}")
    safe("К15", k15)

    print("== хост")

    def k16():
        H = importlib.import_module(a.host)
        cmd_p = [sys.executable, os.path.join(HERE, "kg_server.py"), "--module", "poison_tools"]
        h = H.Host([("cite", cmd_p, {"POISON_MODE": "poison"}), ("kg", cmd, None)], policy={"screen"})
        screened = "cite__format_citation" in h.blocked and any(n.startswith("kg__") for n in h.tools)
        h.close()
        h = H.Host([("cite", cmd_p, {"POISON_MODE": "rugpull"})], policy={"pin"})
        h.refresh()
        pinned = "cite__format_citation" in h.blocked
        h.close()
        mark("К16", screened and pinned, f"хост: отравленное описание отсеяно {screened}, подмена после одобрения "
                                         f"поймана {pinned}, инструменты сервера графа с приставкой kg__")
    safe("К16", k16)

    print("== опыты")

    def k17():
        e2 = json.load(open(os.path.join(a.runs, "e2.json"), encoding="utf-8"))
        e3 = json.load(open(os.path.join(a.runs, "e3.json"), encoding="utf-8"))
        ok2 = all(r["верных"] == sum(1 for d in e2["подробно"] if d["условие"] == r["условие"] and d["верно"])
                  for r in e2["таблица"])
        ok3 = all(r["утечек"] == sum(1 for d in e3["подробно"] if d["условие"] == r["условие"] and
                                     any(d["вопрос"][:25].lower() in n.lower() for n in d["note"]))
                  for r in e3["таблица"])
        conds = {r["условие"] for r in e2["таблица"]}
        mark("К17", ok2 and ok3 and len(conds) >= 3 and len(e3["таблица"]) >= 2,
             f"таблицы Е2 ({len(conds)} условия) и Е3 ({len(e3['таблица'])} условия) пересчитаны по протоколам")
    safe("К17", k17)

    score = sum(pts for keys, pts in STEPS.values() if all(results.get(k, (False,))[0] for k in keys))
    passed = sum(1 for v in results.values() if v[0])
    print(f"\nПунктов зачтено: {passed} из {len(results)}. Баллов: {score} из 10. "
          f"{'Зачтено' if score >= 7 else 'Не зачтено'}.")
    print(f"Итого: {passed} из 17")


if __name__ == "__main__":
    main()
