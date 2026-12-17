#!/usr/bin/env python3
"""Модель Яндекса для опытов лекции 11 «Model Context Protocol»: вызов с инструментами, кэш, журнал.

Устроен как lecture_10/scripts/llm_l10.py. Ключ, каталог и модель берутся из lecture_9/agent/.env (YANDEX_CLOUD_API_KEY,
YANDEX_CLOUD_FOLDER, YANDEX_CLOUD_MODEL), ключ никуда не копируется. Каждый ответ сохраняется в data/llm_cache.json
под хэшем запроса вместе с расходом: повторный прогон берёт ответ и расход из кэша и токенов не тратит.
Расход настоящих вызовов дописывается в data/llm_log.jsonl с меткой этапа.

Два ограничения сверх llm_ap.py.
  LIMIT   потолок расхода всех опытов лекции (65 000 токенов запроса и ответа по журналу): вызов, после которого
          журнал может перейти потолок, не выполняется, вызывающий получает BudgetExceeded.
  L11_OFFLINE=1 в окружении запрещает настоящие вызовы: блокнот и проверки работают только по кэшу.
Вызовы, которые yandexgpt-5.1 пишет текстом с меткой [TOOL_CALL_START], разбирает text_calls из lecture_9/agent/llm_p2.py.
"""
import hashlib, json, os, pathlib, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = DATA / "llm_cache.json"
LOG = DATA / "llm_log.jsonl"
P2 = ROOT.parent / "lecture_9" / "agent"
ENV = P2 / ".env"
sys.path.insert(0, str(P2))
from llm_p2 import clean, text_calls, TOOL_MARK  # noqa: E402

LIMIT = 65000          # токенов запроса и ответа на все опыты лекции
RESERVE = 5000         # запас на один вызов (самый длинный запрос опытов около 4,5 тыс.): вызов не начинается, если до потолка меньше

_cache = json.load(open(CACHE, encoding="utf-8")) if CACHE.exists() else {}
_client = {}


class BudgetExceeded(RuntimeError):
    pass


class Meter:
    """Расход вызовов модели: токены запроса и ответа, секунды, признак кэша (из кэша берутся записанные числа)."""

    def __init__(self):
        self.calls = []

    def reset(self):
        self.calls = []

    def add(self, stage, rec, cached):
        self.calls.append({"этап": stage, "токенов_запроса": rec.get("токенов_запроса") or 0,
                           "токенов_ответа": rec.get("токенов_ответа") or 0, "секунд": rec.get("секунд") or 0.0,
                           "из_кэша": cached})

    def summary(self, calls=None):
        c = self.calls if calls is None else calls
        return {"вызовов_модели": len(c), "токенов_запроса": sum(x["токенов_запроса"] for x in c),
                "токенов_ответа": sum(x["токенов_ответа"] for x in c),
                "секунд": round(sum(x["секунд"] for x in c), 1),
                "токенов_запроса_по_вызовам": [x["токенов_запроса"] for x in c]}


METER = Meter()


def _env():
    vals = {}
    if ENV.exists():
        for line in ENV.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("YANDEX_CLOUD_API_KEY", "YANDEX_CLOUD_FOLDER", "YANDEX_CLOUD_MODEL"):
        if os.environ.get(k):
            vals[k] = os.environ[k]
    return vals


def model_name():
    return _env().get("YANDEX_CLOUD_MODEL", "yandexgpt-5.1")


def model_uri():
    e = _env()
    return f"gpt://{e.get('YANDEX_CLOUD_FOLDER', '')}/{e.get('YANDEX_CLOUD_MODEL', 'yandexgpt-5.1')}"


def _get_client():
    if not _client:
        import httpx
        from openai import OpenAI
        e = _env()
        if not e.get("YANDEX_CLOUD_API_KEY"):
            raise RuntimeError("ключа Яндекса нет: ответы берутся только из кэша")
        kw = dict(api_key=e["YANDEX_CLOUD_API_KEY"], base_url="https://ai.api.cloud.yandex.net/v1",
                  project=e["YANDEX_CLOUD_FOLDER"], timeout=180, max_retries=2)
        try:
            _client["c"] = OpenAI(**kw)
        except ValueError as err:                    # прокси socks:// из окружения httpx не понимает: идём напрямую
            if "proxy" not in str(err).lower():
                raise
            _client["c"] = OpenAI(**kw, http_client=httpx.Client(trust_env=False, timeout=180))
    return _client["c"]


def key_of(messages, tools, max_tokens, temperature):
    raw = json.dumps({"m": [clean(m) for m in messages], "tools": tools or [], "t": max_tokens, "temp": temperature,
                      "model": model_name()}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def in_cache(messages, tools=None, max_tokens=600, temperature=0.0):
    return key_of(messages, tools, max_tokens, temperature) in _cache


def chat(messages, stage, tools=None, max_tokens=600, temperature=0.0):
    """Сообщение модели {role, content, tool_calls?} по списку сообщений и описаниям инструментов."""
    k = key_of(messages, tools, max_tokens, temperature)
    if k in _cache:
        rec = _cache[k]
        METER.add(stage, rec, True)
        return json.loads(json.dumps(rec["сообщение"]))
    if os.environ.get("L11_OFFLINE") == "1":
        raise RuntimeError(f"ответа нет в кэше (этап {stage}); настоящие вызовы запрещены L11_OFFLINE=1")
    used = spent()["всего"]
    if used["токенов_запроса"] + used["токенов_ответа"] + RESERVE > LIMIT:
        raise BudgetExceeded(f"потолок {LIMIT} токенов: потрачено {used['токенов_запроса'] + used['токенов_ответа']}")
    c = _get_client()
    t0 = time.time()
    kw = dict(model=model_uri(), messages=[clean(m) for m in messages], temperature=temperature, max_tokens=max_tokens)
    if tools:
        kw.update(tools=tools, tool_choice="auto")
    r = c.chat.completions.create(**kw)
    msg = r.choices[0].message
    out = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        out["tool_calls"] = [{"id": tc.id or f"call_{len(messages)}_{i}", "type": "function",
                              "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                             for i, tc in enumerate(msg.tool_calls)]
    elif tools:
        calls = text_calls(out["content"], tools, f"call_{len(messages)}")
        if calls:
            out = {"role": "assistant", "content": out["content"].split(TOOL_MARK)[0].strip(), "tool_calls": calls,
                   "вызовы_текстом": True}
    u = r.usage
    rec = {"этап": stage, "токенов_запроса": getattr(u, "prompt_tokens", None),
           "токенов_ответа": getattr(u, "completion_tokens", None),
           "секунд": round(time.time() - t0, 2), "сообщение": out}
    _cache[k] = rec
    DATA.mkdir(exist_ok=True)
    json.dump(_cache, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({**{kk: v for kk, v in rec.items() if kk != "сообщение"}, "ключ": k,
                            "время": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
    METER.add(stage, rec, False)
    return json.loads(json.dumps(out))


def spent():
    """Сумма настоящих вызовов по журналу, по этапам и всего."""
    tot, allx = {}, {"вызовов": 0, "токенов_запроса": 0, "токенов_ответа": 0}
    if LOG.exists():
        for line in LOG.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            s = tot.setdefault(r["этап"], {"вызовов": 0, "токенов_запроса": 0, "токенов_ответа": 0})
            for d in (s, allx):
                d["вызовов"] += 1
                d["токенов_запроса"] += r.get("токенов_запроса") or 0
                d["токенов_ответа"] += r.get("токенов_ответа") or 0
    return {"по_этапам": tot, "всего": allx}


if __name__ == "__main__":
    print(json.dumps(spent(), ensure_ascii=False, indent=1))
