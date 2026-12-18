import asyncio

from httpx import AsyncClient, HTTPStatusError
import os
from loguru import logger
import json

async def web_search(query:str, count:int=10, ori_question:str | None=None, need_content:int=0):
    response = await AsyncClient(verify=False).post(
        "https://api.deepseek.com/v1/tools/search",
        headers={
            "Authorization": f"Bearer {os.getenv('DEEPSEEK_API_KEY')}"
        },
        json={
            "query": query,
            "count": count,
            "ori_question": ori_question,
            "need_content": True if need_content else False
        },
        timeout=90
    )
    response.raise_for_status()
    output = []
    for result in response.json()["results"]:
        output.append(f"# {result.get("title", "")}")
        output.append(f"{result.get("site_name", "")}")
        output.append(f"{result.get("url", "")}")
        output.append(f"Date: {result.get("date", "<unknown>")}")
        output.append("| authority | relevance |")
        output.append("|---|---|")
        output.append(f"| {result.get('authority', '-')} | {result.get('rerank_score', '-')} |\n")
        output.append(f"## Summary:\n{result.get("summary", "<no summary>")}\n")
        output.append(f"## Content:\n{result.get("content", "<not fetched>")}")
        output.append("---\n")

    return "\n".join(output)


async def web_fetch(url:str, max_content_length=5000):
    def _append_seen(url:str):
        from datetime import date
        _seen_path = os.getenv("CLI_AGENT_AUX_FILE")
        if _seen_path:
            logger.debug("Path:", _seen_path)
            try:
                with open(_seen_path, "r", encoding='utf-8') as f:
                    _seen = json.load(f)

                _new_record = {"url": url, "date": date.today().strftime("%Y-%m-%d")}
                _seen["seen"].append(_new_record)
                _seen_txt = json.dumps(_seen, ensure_ascii=False, indent=2)
                open(_seen_path, "w", encoding='utf-8').write(_seen_txt)
                logger.debug("seen.json is now:\n" + _seen_txt)
            except Exception as e:
                logger.error("Failed to append seen.json: ", e)

    _last_error = None
    for i in range(3):
        try:
            response = await AsyncClient(verify=False).post(
                "https://api.deepseek.com/v1/tools/fetch",
                headers={
                    "Authorization": f"Bearer {os.getenv('DEEPSEEK_API_KEY')}"
                },
                json={"url": url},
                timeout=90
            )
            response.raise_for_status()
        except HTTPStatusError as e:
            _last_error = e
            await asyncio.sleep(1.1)
            continue
        else:
            _last_error = None
            break

    if _last_error:
        logger.error(f"Failed to fetch {url} ({_last_error})")
        return ""

    _append_seen(url)
    _content = response.json().get("content", "<no content>")
    if len(_content) > max_content_length:
        _content = _content[:max_content_length] + '...<truncated>'
    output = [
        response.json().get("title", "<untitled>"),
        _content
    ]
    logger.info(f"Fetched {url}")
    return "\n".join(output)


TOOL_DEFINITIONS = [
    ("web_search", web_search, "Search the web for a query. Returns a ranked list of structured results", {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query. Supports operators like 'site:' and quoted phrases. 128 chars max."
            },
            "count": {
                "type": "integer",
                "description": "Number of results to return, between 1 and 50. Default 10.",
                "minimum": 1,
                "maximum": 50,
                "default": 10
            },
            "ori_question": {
                "type": "string",
                "description": "User's original question. Improves query understanding. 128 chars max."
            },
            "need_content": {
                "type": "integer",
                "description": "Whether or not to include page content or not (0 or 1). Default 0.",
            }
        },
        "required": ["query"],
    }),
    ("web_fetch", web_fetch, "Fetch web-page content by URL. Returns its title and content as markdown", {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "URL of a web-page to fetch. 8192 chars max."
            },
            "max_content_length": {
                "type": "integer",
                "description": "Length limit of fetched web-page content. Default 5000",
                "maximum": 10000,
                "default": 5000
            }
        },
        "required": ["url"],
    })

]


def register_all(registry):
    for name, func, desc, params in TOOL_DEFINITIONS:
        registry.register_function(func, name, desc, params)
    logger.info(f"Registered {len(TOOL_DEFINITIONS)} DeepSeek web tools")
