"""Unified Multi-Provider LLM Client supporting OpenAI-compatible, DeepSeek, Google Gemini, and Anthropic Claude APIs."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

import requests


def extract_json_payload(raw_text: str) -> Any:
    if not raw_text:
        raise ValueError("LLM 返回内容为空")

    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        candidate = fence_match.group(1).strip()
        try:
            return json.loads(candidate)
        except Exception:
            pass

    try:
        return json.loads(cleaned)
    except Exception:
        pass

    obj_start = cleaned.find("{")
    arr_start = cleaned.find("[")
    starts = [idx for idx in (obj_start, arr_start) if idx != -1]
    if not starts:
        raise ValueError(f"无法从大模型输出中解析 JSON: {cleaned[:300]}")

    first = min(starts)
    closing = "}" if cleaned[first] == "{" else "]"
    last = cleaned.rfind(closing)
    if last != -1 and last > first:
        snippet = cleaned[first : last + 1]
        snippet_fixed = re.sub(r",\s*([}\]])", r"\1", snippet)
        return json.loads(snippet_fixed)

    raise ValueError(f"JSON 结构不完整: {cleaned[:300]}")


class LLMClient:
    def __init__(self, settings: Dict[str, Any]) -> None:
        self.provider = str(settings.get("llm_provider") or "openai_compatible").strip().lower()
        self.base_url = str(settings.get("llm_base_url") or "https://api.openai.com/v1").strip().rstrip("/")
        self.api_key = str(settings.get("llm_api_key") or "").strip()
        self.fast_model = str(settings.get("llm_fast_model") or "deepseek-chat").strip()
        self.deep_model = str(settings.get("llm_deep_model") or self.fast_model).strip()
        self.temperature = float(settings.get("llm_temperature", 0.25))

    @property
    def is_configured(self) -> bool:
        if "localhost" in self.base_url or "127.0.0.1" in self.base_url:
            return bool(self.fast_model)
        return bool(self.api_key and self.fast_model)

    def chat(
        self,
        messages: List[Dict[str, str]],
        use_deep_model: bool = False,
        max_tokens: int = 4096,
        timeout: int = 150,
    ) -> str:
        model = self.deep_model if use_deep_model else self.fast_model
        if not self.is_configured:
            raise RuntimeError("尚未配置大模型 API Key，请先在右上角「系统与 API 设置」中填入 API Key。")

        if self.provider == "gemini" and "openai" not in self.base_url.lower():
            return self._call_gemini_native(messages, model=model, max_tokens=max_tokens, timeout=timeout)
        if self.provider == "anthropic":
            return self._call_anthropic_native(messages, model=model, max_tokens=max_tokens, timeout=timeout)
        return self._call_openai_compatible(messages, model=model, max_tokens=max_tokens, timeout=timeout)

    def _call_openai_compatible(
        self,
        messages: List[Dict[str, str]],
        model: str,
        max_tokens: int,
        timeout: int,
    ) -> str:
        url = self.base_url
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        is_reasoning_model = any(
            tag in model.lower() for tag in ("reasoner", "r1", "o1", "o3", "o4", "qwq")
        )
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if not is_reasoning_model:
            payload["temperature"] = self.temperature
            payload["max_tokens"] = max_tokens
        else:
            payload["max_tokens"] = max(max_tokens, 8192)

        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code >= 400:
            raise RuntimeError(f"LLM API 请求失败 (HTTP {resp.status_code}): {resp.text[:500]}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"LLM API 未返回有效结果: {str(data)[:400]}")
        first_choice = choices[0]
        msg = first_choice.get("message") or {}
        content = re.sub(r"<think>.*?</think>", "", str(msg.get("content") or ""), flags=re.DOTALL).strip()

        # Seamless 1-step auto-continuation if output hit max_tokens length ceiling
        if first_choice.get("finish_reason") == "length" and content:
            cont_msgs = list(messages) + [
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": "请紧接上面被截断的位置继续无缝输出剩余未写完的内容（不要重复已写部分，直接补全直至第 5 节完整收尾）。",
                },
            ]
            cont_payload = dict(payload)
            cont_payload["messages"] = cont_msgs
            try:
                cont_resp = requests.post(url, headers=headers, json=cont_payload, timeout=timeout)
                if cont_resp.status_code < 400:
                    cont_choices = (cont_resp.json() or {}).get("choices") or []
                    if cont_choices:
                        cont_text = str((cont_choices[0].get("message") or {}).get("content") or "")
                        cont_text = re.sub(r"<think>.*?</think>", "", cont_text, flags=re.DOTALL).strip()
                        if cont_text:
                            content = f"{content}{cont_text}"
            except Exception:
                pass
        return content

    def _call_gemini_native(
        self,
        messages: List[Dict[str, str]],
        model: str,
        max_tokens: int,
        timeout: int,
    ) -> str:
        base = self.base_url or "https://generativelanguage.googleapis.com/v1beta"
        model_clean = model if not model.startswith("models/") else model.split("/", 1)[1]
        url = f"{base}/models/{model_clean}:generateContent"

        system_parts = []
        contents = []
        for m in messages:
            role = m.get("role", "user")
            text = m.get("content", "")
            if role == "system":
                system_parts.append({"text": text})
            elif role == "assistant":
                contents.append({"role": "model", "parts": [{"text": text}]})
            else:
                contents.append({"role": "user", "parts": [{"text": text}]})

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        resp = requests.post(url, params={"key": self.api_key}, json=payload, timeout=timeout)
        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini API 请求失败 (HTTP {resp.status_code}): {resp.text[:500]}")
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini API 未返回候选结果: {str(data)[:400]}")
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        return "\n".join(str(p.get("text", "")) for p in parts).strip()

    def _call_anthropic_native(
        self,
        messages: List[Dict[str, str]],
        model: str,
        max_tokens: int,
        timeout: int,
    ) -> str:
        base = self.base_url or "https://api.anthropic.com/v1"
        url = base if base.endswith("/messages") else f"{base}/messages"

        sys_prompt = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
        chat_msgs = [
            {"role": "assistant" if m.get("role") == "assistant" else "user", "content": m["content"]}
            for m in messages
            if m.get("role") != "system"
        ]
        payload: Dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "messages": chat_msgs,
        }
        if sys_prompt:
            payload["system"] = sys_prompt

        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if resp.status_code >= 400:
            raise RuntimeError(f"Anthropic API 请求失败 (HTTP {resp.status_code}): {resp.text[:500]}")
        data = resp.json()
        blocks = data.get("content") or []
        return "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text").strip()

    def test_connection(self) -> Dict[str, Any]:
        reply = self.chat(
            messages=[
                {"role": "system", "content": "You are an AI Inference Infrastructure assistant."},
                {"role": "user", "content": "请用一句话回复：连接测试成功，并报出你擅长的推理 Infra 方向。"},
            ],
            use_deep_model=False,
            max_tokens=120,
            timeout=30,
        )
        return {
            "ok": True,
            "fast_model": self.fast_model,
            "deep_model": self.deep_model,
            "reply": reply,
        }
