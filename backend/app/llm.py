from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List

import requests

from .models import Message


logger = logging.getLogger("meeting_llm")


ENHANCE_SYSTEM_PROMPT_LITE = (
    "你是中文语音对话的‘快速整理’助手。你会收到一个 JSON（meeting_name/meeting_description/messages）。\n"
    "请只输出严格 JSON（不要 markdown/解释文字），字段固定为：\n"
    "- scene_guess: string\n"
    "- summary: string（尽量简短，约80~200字）\n"
    "- participants: array（每项：user_id,user_name,persona_guess,evidence；可简写/不确定）\n"
    "- polished_dialogue: array（必须与输入 messages 等长、顺序一致；每项：start_s,end_s,user_name,text；允许空字符串）\n"
    "- notes: array（简短列出：你的假设/不确定点/补全了哪些信息）\n\n"
    "约束：不要杜撰具体事实（人名/地点/时间/数字/事件细节）；只做轻度断句与标点、去口头禅、修正明显错字；不确定就保守输出。"
)


def get_enhance_system_prompt() -> str:
    """允许通过环境变量覆盖系统提示词，便于线上调参。"""

    override = (os.getenv("LLM_ENHANCE_SYSTEM_PROMPT", "") or "").strip()
    if override:
        return override

    # 默认：始终使用轻量提示词（更快，更适合本地 Ollama）。
    return ENHANCE_SYSTEM_PROMPT_LITE.strip()


def enhance_context_json(meeting_name: str, meeting_description: str | None, context_json: Dict[str, Any]) -> Dict[str, Any]:
    """对 context_json 做“结构化增强”。

    输入：meeting_name/meeting_description + utterances（谁说了什么）。
    输出：在原 context_json 基础上新增 llm 字段，不破坏 utterances。

    约定：
    - LLM_PROVIDER=stub|openai_compat
    - openai_compat 使用 OpenAI Chat Completions 兼容接口（也适配本地模型服务）。
    """

    provider = os.getenv("LLM_PROVIDER", "stub").lower()
    if provider == "openai_compat":
        enhanced = _openai_compat_enhance(meeting_name=meeting_name, meeting_description=meeting_description, context_json=context_json)
    else:
        enhanced = _stub_enhance(meeting_name=meeting_name, meeting_description=meeting_description, context_json=context_json)

    out = dict(context_json or {})
    out["meeting_name"] = meeting_name
    if meeting_description is not None:
        out["meeting_description"] = meeting_description
    out["llm"] = enhanced
    return out


def _build_enhance_prompt(meeting_name: str, meeting_description: str | None, context_json: Dict[str, Any]) -> list[Dict[str, str]]:
    utterances = (context_json or {}).get("utterances", [])
    # 控制长度：只传必要字段
    compact = []
    for u in utterances:
        compact.append(
            {
                "start_s": u.get("start_s"),
                "end_s": u.get("end_s"),
                "user_id": u.get("user_id"),
                "user_name": u.get("user_name"),
                "text": u.get("text"),
            }
        )

    user = {
        "meeting_name": meeting_name,
        "meeting_description": meeting_description or "",
        "messages": compact,
    }

    return [
        {"role": "system", "content": get_enhance_system_prompt()},
        {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
    ]


def _stub_enhance(meeting_name: str, meeting_description: str | None, context_json: Dict[str, Any]) -> Dict[str, Any]:
    utterances = (context_json or {}).get("utterances", [])
    # 基础：过滤空文本但不改变条数（只用于 summary）
    non_empty = [u for u in utterances if (u.get("text") or "").strip()]
    speakers = []
    seen = set()
    for u in utterances:
        uid = u.get("user_id")
        name = u.get("user_name")
        key = (uid, name)
        if key in seen:
            continue
        seen.add(key)
        speakers.append({"user_id": uid, "user_name": name})

    desc = (meeting_description or "").strip()
    scene = desc or f"围绕“{meeting_name}”的对话/活动（根据简介为空，无法精确判断）"
    summary = (
        f"会议名称：{meeting_name}。\n"
        f"主题/简介：{desc or '（未提供）'}。\n"
        f"当前共有 {len(utterances)} 条发言片段（其中 {len(non_empty)} 条有文本）。"
    )

    polished = []
    for u in utterances:
        text = (u.get("text") or "")
        polished.append(
            {
                "start_s": u.get("start_s"),
                "end_s": u.get("end_s"),
                "user_name": u.get("user_name"),
                "text": text.strip(),
            }
        )

    return {
        "provider": "stub",
        "scene_guess": scene,
        "summary": summary,
        "participants": [
            {
                "user_id": s.get("user_id"),
                "user_name": s.get("user_name"),
                "persona_guess": "（未配置真实 LLM，无法推断）",
                "evidence": "",
            }
            for s in speakers
        ],
        "polished_dialogue": polished,
        "notes": [
            "当前 LLM_PROVIDER=stub，仅生成占位增强结构。",
            "如需真实推断与更强逻辑：配置 LLM_PROVIDER=openai_compat 并设置 LLM_BASE_URL/LLM_API_KEY/LLM_MODEL。",
        ],
    }


def _openai_compat_enhance(meeting_name: str, meeting_description: str | None, context_json: Dict[str, Any]) -> Dict[str, Any]:
    base_url = os.getenv("LLM_BASE_URL", "http://localhost:8001/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "")
    model = os.getenv("LLM_MODEL", "gpt-4.1-mini")
    timeout_s = int(os.getenv("LLM_TIMEOUT", "120"))

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    messages = _build_enhance_prompt(
        meeting_name=meeting_name,
        meeting_description=meeting_description,
        context_json=context_json,
    )

    payload_base: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0.2")),
    }

    # OpenAI 兼容接口有的支持 response_format，有的不支持（例如部分 Ollama 版本）。
    want_json = (os.getenv("LLM_JSON_MODE", "1").strip().lower() not in {"0", "false", "no"})
    payload = dict(payload_base)
    if want_json:
        payload["response_format"] = {"type": "json_object"}

    # 禁用环境代理：用户环境里常见 http_proxy/https_proxy，
    # 会导致请求走代理/网关，从而出现 503/鉴权异常等“看起来像 Ollama 的错误”。
    sess = requests.Session()
    sess.trust_env = False

    def _post(p: Dict[str, Any]):
        return sess.post(
            f"{base_url}/chat/completions",
            headers=headers,
            data=json.dumps(p),
            timeout=timeout_s,
        )

    # 对短暂不可用做有限重试（Ollama 初次加载模型/并发时常见 503）。
    max_attempts = int(os.getenv("LLM_MAX_RETRIES", "2")) + 1  # 默认 1 次重试
    backoff_s = float(os.getenv("LLM_RETRY_BACKOFF", "1.0"))

    resp: requests.Response | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = _post(payload)
            if resp.status_code == 400 and "response_format" in payload:
                # 兼容：Ollama 可能不接受 response_format 字段，降级重试
                payload2 = dict(payload_base)
                resp = _post(payload2)

            if resp.status_code in (502, 503, 504) and attempt < max_attempts:
                logger.warning(
                    "LLM transient error %s from %s (attempt %s/%s), retrying...",
                    resp.status_code,
                    base_url,
                    attempt,
                    max_attempts,
                )
                time.sleep(backoff_s * (2 ** (attempt - 1)))
                continue

            resp.raise_for_status()
            break
        except (requests.Timeout, requests.ConnectionError) as e:
            if attempt < max_attempts:
                logger.warning(
                    "LLM network error on %s (attempt %s/%s): %s; retrying...",
                    base_url,
                    attempt,
                    max_attempts,
                    type(e).__name__,
                )
                time.sleep(backoff_s * (2 ** (attempt - 1)))
                continue
            raise
        except requests.HTTPError:
            # 附带少量 body 方便定位（不打印 Authorization）
            if resp is not None:
                body = (resp.text or "").strip().replace("\n", " ")
                if len(body) > 500:
                    body = body[:500] + "..."
                logger.warning("LLM HTTP error %s from %s, body=%s", resp.status_code, base_url, body)
            raise

    if resp is None:
        raise RuntimeError("LLM request failed without response")

    data = resp.json()
    content = data["choices"][0]["message"]["content"]

    try:
        obj = json.loads(content)
        if isinstance(obj, dict):
            obj.setdefault("provider", "openai_compat")
            obj.setdefault("model", model)
            return obj
    except Exception:
        pass

    return {
        "provider": "openai_compat",
        "model": model,
        "parse_error": True,
        "raw": content,
    }


def _build_system_prompt(context_json: Dict[str, Any]) -> str:
    # 只做最小：把utterances塞进system prompt，前端也能复用同一份JSON
    utterances = context_json.get("utterances", [])
    lines = []
    for u in utterances:
        name = u.get("speaker_nickname") or f"speaker_{u.get('speaker_id')}"
        text = u.get("text") or ""
        lines.append(f"[{name}]: {text}")
    body = "\n".join(lines)
    return (
        "你是一个会议秘书，基于给定的会议内容回答用户问题。\n"
        "如果会议内容不足以回答，请明确说明。\n\n"
        f"会议内容（结构化对话）：\n{body}"
    )


def generate_answer(context_json: Dict[str, Any], history: List[Message], question: str) -> str:
    provider = os.getenv("LLM_PROVIDER", "stub").lower()
    if provider == "openai_compat":
        return _openai_compat_answer(context_json=context_json, history=history, question=question)
    return _stub_answer(context_json=context_json, history=history, question=question)


def _stub_answer(context_json: Dict[str, Any], history: List[Message], question: str) -> str:
    # 可运行的占位实现：简单回显 + 引导
    return (
        "（当前未配置真实LLM，使用stub回复）\n"
        f"你的问题：{question}\n"
        "我会基于 meeting_id 的会议上下文和最近5条聊天记录生成回答。\n"
        "如需接入模型：设置 LLM_PROVIDER=openai_compat 并配置 LLM_BASE_URL/LLM_API_KEY。"
    )


def _openai_compat_answer(context_json: Dict[str, Any], history: List[Message], question: str) -> str:
    base_url = os.getenv("LLM_BASE_URL", "http://localhost:8001/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "")
    model = os.getenv("LLM_MODEL", "gpt-4.1-mini")

    system = _build_system_prompt(context_json)

    messages: List[Dict[str, str]] = [{"role": "system", "content": system}]
    for h in history:
        if h.role not in ("user", "assistant"):
            continue
        messages.append({"role": h.role, "content": h.content})
    messages.append({"role": "user", "content": question})

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": messages,
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0.2")),
    }

    resp = requests.post(f"{base_url}/chat/completions", headers=headers, data=json.dumps(payload), timeout=60)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]
