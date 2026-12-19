#!/usr/bin/env python3
"""Выбор модели для агента практикума 2: Yandex AI Studio, любой OpenAI-совместимый сервер, Ollama или запись.

pick_llm(backend=None) возвращает (функция-модель или None, описание). Функция-модель имеет вид llm(messages, tools)
и возвращает словарь сообщения ассистента, как agent_core.openai_llm. Каждый вызов записывается в METER: токены и время.

Порядок выбора, если backend не задан ни аргументом, ни переменной LLM_BACKEND:
  1. заданы YANDEX_CLOUD_API_KEY и YANDEX_CLOUD_FOLDER   →  Yandex AI Studio через OpenAI-совместимый API
  2. задан LLM_API_KEY                                   →  любой OpenAI-совместимый сервер, как в практикуме 1
  3. отвечает Ollama на этой машине                      →  qwen-agent или первая модель qwen
  4. иначе None: ask.py и блокнот показывают запись прогона или план заглушки, инструменты работают по-настоящему

Переменные окружения. Их можно записать в файл .env рядом с этим файлом (образец .env.example), файл .env в git не идёт:
  YANDEX_CLOUD_API_KEY   секретная часть API-ключа сервисного аккаунта с ролью ai.languageModels.user или IAM-токен t1.…
  YANDEX_CLOUD_FOLDER    идентификатор каталога Yandex Cloud
  YANDEX_CLOUD_MODEL     модель: yandexgpt-5.1 (по умолчанию), yandexgpt-5-pro, aliceai-llm, aliceai-llm-flash,
                         qwen3.6-35b-a3b, deepseek-v4.1-flash, или полный URI gpt://<каталог>/<модель>
  YANDEX_BASE_URL        адрес API, по умолчанию https://ai.api.cloud.yandex.net/v1
  LLM_API_KEY, LLM_BASE_URL, LLM_MODEL   любой OpenAI-совместимый сервер
  OLLAMA_HOST, AGENT_MODEL               Ollama, по умолчанию 127.0.0.1:11434 и qwen-agent
  LLM_TIMEOUT (120 с), LLM_TEMPERATURE (0), LLM_MAX_TOKENS (1500)
"""
import json
import os
import pathlib
import re
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
YANDEX_BASE = "https://ai.api.cloud.yandex.net/v1"
YANDEX_MODEL = "yandexgpt-5.1"


def load_env(path=None):
    """Строки KEY=VALUE из .env попадают в окружение, если переменная ещё не задана. Возвращает список имён."""
    path = pathlib.Path(path or HERE / ".env")
    if not path.exists():
        return []
    keys = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if k.startswith("export "):
            k = k[len("export "):].strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v
            keys.append(k)
    return keys


def _num(name, default):
    return float(os.environ.get(name, default))


class Meter:
    """Учёт вызовов модели: секунды, токены запроса и ответа."""

    def __init__(self):
        self.calls = []

    def add(self, seconds, prompt, completion):
        self.calls.append({"секунд": round(seconds, 2), "токенов запроса": prompt, "токенов ответа": completion})

    def reset(self):
        self.calls = []

    def summary(self):
        c = self.calls
        return {"вызовов модели": len(c), "секунд": round(sum(x["секунд"] for x in c), 1),
                "токенов запроса": sum(x["токенов запроса"] for x in c),
                "токенов ответа": sum(x["токенов ответа"] for x in c),
                "токенов запроса по вызовам": [x["токенов запроса"] for x in c]}


METER = Meter()


def clean(m):
    """Сообщение для API: только поля, которые понимает любой OpenAI-совместимый сервер."""
    out = {"role": m["role"], "content": m.get("content") if m.get("content") is not None else ""}
    if m.get("tool_calls"):
        out["tool_calls"] = [{"id": tc["id"], "type": "function",
                              "function": {"name": tc["function"]["name"],
                                           "arguments": tc["function"].get("arguments") or "{}"}}
                             for tc in m["tool_calls"]]
    if m.get("tool_call_id"):
        out["tool_call_id"] = m["tool_call_id"]
    return out


def _local(url):
    return any(h in (url or "") for h in ("127.0.0.1", "localhost", "[::1]"))


def _client(base_url, api_key, project=None):
    """Клиент OpenAI SDK. Для локального адреса системный прокси не используется и повторов нет.
    Прокси из окружения со схемой, которую httpx не понимает (например socks:// в ALL_PROXY), не используется:
    клиент пишет об этом строку и идёт к модели напрямую."""
    from openai import OpenAI
    kw = dict(api_key=api_key, base_url=base_url, timeout=_num("LLM_TIMEOUT", 120), max_retries=2)
    if project:
        kw["project"] = project                     # заголовок OpenAI-Project: каталог Yandex Cloud
    if _local(base_url):
        import httpx
        kw["http_client"] = httpx.Client(trust_env=False, timeout=kw["timeout"])
        kw["max_retries"] = 0
    try:
        return OpenAI(**kw)
    except ValueError as e:                         # схема прокси, неизвестная httpx
        if "proxy" not in str(e).lower():
            raise
        import httpx
        print(f"    [прокси из окружения не подходит ({e}), запрос к модели идёт напрямую]")
        kw["http_client"] = httpx.Client(trust_env=False, timeout=kw["timeout"])
        return OpenAI(**kw)


TOOL_MARK = "[TOOL_CALL_START]"


def text_calls(content, tools, prefix="call_text"):
    """Вызовы, которые модель записала текстом: «[TOOL_CALL_START]имя» и, если есть, аргументы JSON после имени.
    Так YandexGPT 5.1 отвечает на вопрос о готовности статей, когда вызывает сразу несколько инструментов без
    аргументов: сервер не превращает запись в tool_calls (проверено 20.11.2026). Возвращает список вызовов,
    если все имена есть среди инструментов, иначе None."""
    if not content or TOOL_MARK not in content or not tools:
        return None
    names = {t["function"]["name"] for t in tools}
    calls, dec = [], json.JSONDecoder()
    for i, part in enumerate(content.split(TOOL_MARK)[1:]):
        part = part.strip()
        m = re.match(r"[A-Za-z_][\w.-]*", part)
        if not m or m.group(0) not in names:
            return None
        rest, args = part[m.end():].strip(), {}
        if rest.startswith("{"):
            try:
                args, _ = dec.raw_decode(rest)
            except ValueError:
                return None
        calls.append({"id": f"{prefix}_{i}", "type": "function",
                      "function": {"name": m.group(0), "arguments": json.dumps(args, ensure_ascii=False)}})
    return calls or None


def make_llm(client, model):
    """Функция-модель для run_agent: запрос Chat Completions с описаниями инструментов."""
    def llm(messages, tools):
        t0 = time.time()
        kw = dict(model=model, messages=[clean(m) for m in messages],
                  temperature=_num("LLM_TEMPERATURE", 0), max_tokens=int(_num("LLM_MAX_TOKENS", 1500)))
        if tools:
            kw.update(tools=tools, tool_choice="auto")
        r = client.chat.completions.create(**kw, reasoning_effort="none")
        msg = r.choices[0].message
        out = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            out["tool_calls"] = [{"id": tc.id or f"call_{len(messages)}_{i}", "type": "function",
                                  "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                                 for i, tc in enumerate(msg.tool_calls)]
        else:
            calls = text_calls(out["content"], tools, f"call_{len(messages)}")
            if calls:
                print("    [вызовы записаны текстом с меткой [TOOL_CALL_START], приложение разобрало их]")
                out = {"role": "assistant", "content": out["content"].split(TOOL_MARK)[0].strip(), "tool_calls": calls}
        u = r.usage
        METER.add(time.time() - t0, getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)
        return out
    return llm


NUDGE = "Ответ без вызова инструментов не принимается. Сначала вызови нужные инструменты, затем отвечай по их результатам."


def tools_first(llm, attempts=2):
    """Пока в разговоре нет ни одного результата инструмента, ответ без вызовов не принимается: модель получает
    напоминание и отвечает ещё раз. Пришла из практикума 1, где без неё маленькая локальная модель отвечала сразу.
    Стоит на всех моделях: крупным не мешает и держит правило 1 из AGENTS.md."""
    def wrapped(messages, tools):
        m = llm(messages, tools)
        if not tools or any(x.get("role") == "tool" for x in messages):
            return m
        extra = []
        for _ in range(attempts):
            if m.get("tool_calls"):
                return m
            print("    [ответ без вызова инструментов, модели отправлено напоминание]")
            extra += [m, {"role": "user", "content": NUDGE}]
            m = llm(messages + extra, tools)
        return m
    return wrapped


def ollama_models(host=None):
    """Имена моделей Ollama. Пустой список, если сервер не отвечает. Прокси не используется."""
    host = host or os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{host}/api/tags", timeout=2) as r:
            return sorted(m.get("name") or m.get("model") for m in json.load(r).get("models", []))
    except Exception:
        return []


def yandex_settings():
    """Ключ, каталог, модель и адрес Яндекса из окружения. Ключа в описании нет."""
    key = os.environ.get("YANDEX_CLOUD_API_KEY", "")
    folder = os.environ.get("YANDEX_CLOUD_FOLDER", "")
    name = os.environ.get("YANDEX_CLOUD_MODEL", YANDEX_MODEL)
    uri = name if name.startswith("gpt://") else f"gpt://{folder}/{name}"
    return key, folder, name, uri, os.environ.get("YANDEX_BASE_URL", YANDEX_BASE)


def pick_llm(backend=None):
    """Модель по порядку: Яндекс, OpenAI-совместимый сервер, Ollama. Каждая обёрнута в tools_first.
    Возвращает (llm или None, описание)."""
    load_env()
    backend = backend or os.environ.get("LLM_BACKEND", "")
    key, folder, name, uri, base = yandex_settings()
    if backend in ("", "yandex") and key and folder:
        return tools_first(make_llm(_client(base, key, project=folder), uri)), f"Yandex AI Studio, модель {name}, адрес {base}"
    if backend == "yandex":
        return None, "для Яндекса нужны YANDEX_CLOUD_API_KEY и YANDEX_CLOUD_FOLDER"
    if backend in ("", "openai") and os.environ.get("LLM_API_KEY"):
        base_url, model = os.environ.get("LLM_BASE_URL"), os.environ.get("LLM_MODEL", "gpt-4o-mini")
        return tools_first(make_llm(_client(base_url, os.environ["LLM_API_KEY"]), model)), f"модель {model} через {base_url}"
    if backend in ("", "ollama"):
        host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
        names = ollama_models(host)
        want = os.environ.get("AGENT_MODEL", "qwen-agent")
        want = want if ":" in want else want + ":latest"
        chosen = want if want in names else next((n for n in names if "qwen" in n.lower()), names[0] if names else None)
        if chosen:
            llm = tools_first(make_llm(_client(f"http://{host}/v1", "ollama"), chosen))
            return llm, f"локальная модель {chosen} через Ollama {host}"
    return None, "модели нет: заданы ни ключ Яндекса, ни LLM_API_KEY, Ollama не отвечает"


def status():
    """Сводка настройки без секретов: для ask.py --status и setup_check.py."""
    load_env()
    key, folder, name, uri, base = yandex_settings()
    mask = (key[:4] + "…" + f" ({len(key)} знаков, " + ("IAM-токен" if key.startswith("t1.") else "API-ключ") + ")") if key else "нет"
    return {"ключ Яндекса": mask, "каталог": folder or "нет", "модель Яндекса": name, "адрес": base,
            "LLM_API_KEY": "задан" if os.environ.get("LLM_API_KEY") else "нет",
            "Ollama": ", ".join(ollama_models()) or "не отвечает"}
