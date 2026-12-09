import json
import os
import time

import requests

API_URL = "https://api.deepseek.com/chat/completions"
MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")


def chat(messages, temperature=0.2, max_tokens=2048, json_mode=False, retries=4):
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("缺少环境变量 DEEPSEEK_API_KEY")
    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    last = None
    for attempt in range(retries):
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=180)
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"].get("content") or ""
                if content.strip():
                    return content
                last = "empty_content"
            else:
                last = f"HTTP {resp.status_code}: {resp.text[:500]}"
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"DeepSeek 调用失败: {last}")


def chat_json(messages, temperature=0.2, max_tokens=2048, retries=4):
    last = None
    for attempt in range(3):
        content = chat(messages, temperature=temperature, max_tokens=max_tokens, json_mode=True, retries=retries)
        content = (content or "").strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.startswith("json"):
                content = content[4:].strip()
        try:
            return json.loads(content, strict=False)
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}; raw={content[:300]!r}"
            time.sleep(1)
    raise RuntimeError(f"DeepSeek JSON 解析失败: {last}")


if __name__ == "__main__":
    print(chat([{"role": "user", "content": "只回复两个字：你好"}]))
