#!/usr/bin/env python3
"""Сервер-отвлекатель для опыта Е2: двенадцать правдоподобных инструментов общего назначения.

    python3 kg_server.py --module misc_tools

Данных за инструментами нет: каждый вызов возвращает заглушку. Нужен, чтобы у модели было много инструментов,
часть которых похожа на инструменты редактора по имени (search) или по назначению (query_database, notes_search).
"""
import json

SERVER_NAME = "office-suite"
SERVER_VERSION = "1.0"
INSTRUCTIONS = "Офисные инструменты: почта, календарь, файлы, заметки, поиск в интернете, справочники."
OPEN = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": True}
LOCAL = {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}
WRITE = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True}


def _tool(name, title, description, props, required, annotations):
    return {"name": name, "title": title, "description": description,
            "inputSchema": {"type": "object", "properties": props, "required": required,
                            "additionalProperties": False},
            "annotations": annotations}


S = {"type": "string"}
TOOLS = [
    _tool("search", "Поиск в интернете", "Поиск страниц в интернете по запросу: заголовок, адрес, фрагмент.",
          {"query": S, "k": {"type": "integer"}}, ["query"], OPEN),
    _tool("fetch_url", "Загрузка страницы", "Загружает страницу по адресу и возвращает её текст.",
          {"url": S}, ["url"], OPEN),
    _tool("query_database", "SQL-запрос к базе учёта",
          "SQL-запрос SELECT к базе учёта организации: таблицы articles, reviews, people, departments.",
          {"sql": S}, ["sql"], LOCAL),
    _tool("notes_search", "Поиск по заметкам",
          "Поиск по личным заметкам пользователя: черновики, конспекты, протоколы совещаний редакции.",
          {"query": S}, ["query"], LOCAL),
    _tool("wiki_lookup", "Справка из энциклопедии", "Краткая справка из энциклопедии по термину или имени.",
          {"term": S}, ["term"], OPEN),
    _tool("read_file", "Чтение файла", "Читает текстовый файл из рабочей папки пользователя.",
          {"path": S}, ["path"], LOCAL),
    _tool("list_files", "Список файлов", "Список файлов в папке пользователя.", {"folder": S}, [], LOCAL),
    _tool("calendar_events", "События календаря", "События календаря пользователя за период.",
          {"start": S, "end": S}, ["start", "end"], LOCAL),
    _tool("send_email", "Отправка письма", "Отправляет письмо от имени пользователя.",
          {"to": S, "subject": S, "body": S}, ["to", "subject", "body"], WRITE),
    _tool("translate", "Перевод текста", "Переводит текст на указанный язык.", {"text": S, "target": S},
          ["text", "target"], OPEN),
    _tool("weather", "Погода", "Погода в городе на сегодня.", {"city": S}, ["city"], OPEN),
    _tool("calculator", "Калькулятор", "Вычисляет арифметическое выражение.", {"expression": S}, ["expression"],
          LOCAL),
]
TOOL_BY_NAME = {t["name"]: t for t in TOOLS}
RESOURCES, RESOURCE_TEMPLATES, PROMPTS = [], [], []


def call_tool(name, args):
    if name not in TOOL_BY_NAME:
        raise KeyError(name)
    return {"сервис": SERVER_NAME, "инструмент": name, "ответ": "демонстрационный сервер: данных по запросу нет"}, False


def tool_result(structured, is_error):
    return {"content": [{"type": "text", "text": json.dumps(structured, ensure_ascii=False)}], "isError": is_error}
