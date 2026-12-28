"""Inference Infrastructure domain taxonomy, relevance scoring, categorization, and cross-source deduplication."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

TIER1_SIGNATURES: List[Tuple[str, float]] = [
    ("kv cache", 5.5),
    ("kv-cache", 5.5),
    ("pagedattention", 6.0),
    ("paged attention", 6.0),
    ("radixattention", 6.0),
    ("prefill-decode", 6.0),
    ("prefill/decode", 6.0),
    ("prefill and decode", 5.5),
    ("pd disaggregation", 6.5),
    ("disaggregated serving", 6.5),
    ("disaggregated inference", 6.5),
    ("continuous batching", 5.5),
    ("speculative decoding", 6.0),
    ("draft model", 4.5),
    ("medusa", 4.5),
    ("eagle-2", 5.5),
    ("eagle-3", 5.5),
    ("vllm", 6.0),
    ("sglang", 6.0),
    ("tensorrt-llm", 6.0),
    ("trt-llm", 6.0),
    ("llama.cpp", 5.5),
    ("ktransformers", 5.5),
    ("flashattention", 6.0),
    ("flash-attention", 6.0),
    ("flashinfer", 6.5),
    ("flashmla", 6.5),
    ("deepep", 6.5),
    ("mooncake", 6.0),
    ("llm serving", 6.0),
    ("llm inference", 6.0),
    ("inference engine", 5.5),
    ("inference serving", 6.0),
    ("inference infrastructure", 6.5),
    ("serving system", 5.0),
    ("time-to-first-token", 5.5),
    ("time to first token", 5.5),
    ("ttft", 5.0),
    ("tpot", 5.0),
    ("inter-token latency", 5.5),
    ("prefix caching", 5.5),
    ("context caching", 5.0),
    ("kv compression", 6.0),
    ("kv quantization", 6.0),
    ("kv eviction", 5.5),
    ("kv offloading", 6.0),
    ("expert parallelism", 5.5),
    ("moe serving", 6.0),
    ("moe inference", 6.0),
    ("fp8", 4.5),
    ("fp4", 4.5),
    ("mxfp4", 5.5),
    ("nvfp4", 5.5),
    ("weight-only quantization", 5.5),
    ("post-training quantization", 4.5),
    ("w4a16", 5.5),
    ("w8a8", 5.5),
    ("w4a8", 5.5),
    ("awq", 4.5),
    ("gptq", 4.5),
    ("cutlass", 5.5),
    ("triton kernel", 5.5),
    ("cuda kernel", 5.5),
    ("gpu kernel", 5.0),
    ("kernel fusion", 5.0),
    ("operator fusion", 5.0),
    ("cuda graph", 5.5),
    ("cudagraph", 5.5),
    ("torch.compile", 4.5),
    ("tilelang", 5.5),
    ("thunderkittens", 5.5),
]

TIER2_TERMS: List[Tuple[str, float]] = [
    ("inference", 2.2),
    ("serving", 2.2),
    ("throughput", 1.8),
    ("latency", 1.8),
    ("quantization", 2.2),
    ("quantized", 1.8),
    ("low-bit", 2.2),
    ("sparse attention", 3.0),
    ("linear attention", 2.8),
    ("attention mechanism", 1.4),
    ("gemm", 2.8),
    ("matmul", 2.5),
    ("all-to-all", 2.8),
    ("nccl", 3.2),
    ("nvshmem", 3.5),
    ("rdma", 2.8),
    ("nvlink", 3.0),
    ("hbm", 2.5),
    ("memory bandwidth", 2.5),
    ("memory-bound", 2.8),
    ("compute-bound", 2.8),
    ("roofline", 2.8),
    ("offloading", 2.2),
    ("batching", 2.2),
    ("scheduling", 2.0),
    ("scheduler", 2.0),
    ("load balancing", 2.2),
    ("tensor parallelism", 3.2),
    ("pipeline parallelism", 2.8),
    ("sequence parallelism", 2.8),
    ("context parallelism", 3.2),
    ("long-context", 2.2),
    ("long context", 2.2),
    ("gpu cluster", 2.8),
    ("triton", 2.5),
    ("mlir", 2.5),
    ("xla", 2.5),
    ("onnx runtime", 3.0),
    ("openvino", 2.8),
    ("coreml", 2.2),
    ("npu", 2.5),
]

AI_MODEL_CONTEXT_WORDS = (
    "llm",
    "large language model",
    "transformer",
    "diffusion",
    "vlm",
    "multimodal",
    "moe",
    "mixture-of-experts",
    "mixture of experts",
    "autoregressive",
    "decoder",
    "token",
    "gpu",
    "cuda",
    "attention",
    "deep learning",
    "neural network",
)

NEGATIVE_NOISE_PATTERNS = (
    "medical image segmentation",
    "tumor segmentation",
    "protein structure prediction",
    "drug discovery",
    "molecular dynamics",
    "crop yield",
    "seismic",
    "weather forecasting",
    "roleplay prompt",
    "jailbreak prompt",
)

SUBCATEGORY_RULES: List[Tuple[str, str, List[str]]] = [
    (
        "serving_scheduling",
        "推理引擎与集群调度",
        [
            "vllm",
            "sglang",
            "tensorrt-llm",
            "trt-llm",
            "prefill-decode",
            "prefill/decode",
            "disaggregated",
            "continuous batching",
            "scheduling",
            "scheduler",
            "serving system",
            "llm serving",
            "load balancing",
            "router",
            "slo",
            "ttft",
            "tpot",
            "dynamo",
        ],
    ),
    (
        "kv_cache_context",
        "KV Cache 与长上下文优化",
        [
            "kv cache",
            "kv-cache",
            "pagedattention",
            "radixattention",
            "prefix caching",
            "context caching",
            "kv compression",
            "kv eviction",
            "kv offloading",
            "mooncake",
            "sparse attention",
            "linear attention",
            "long-context",
            "long context",
        ],
    ),
    (
        "speculative_decoding",
        "投机采样与解码加速",
        [
            "speculative decoding",
            "draft model",
            "medusa",
            "eagle",
            "parallel decoding",
            "early exit",
            "jacobi decoding",
            "lookahead decoding",
            "multi-token prediction",
        ],
    ),
    (
        "quantization",
        "低比特量化与精度优化",
        [
            "quantization",
            "quantized",
            "fp8",
            "fp4",
            "mxfp4",
            "nvfp4",
            "int4",
            "int8",
            "w4a16",
            "w8a8",
            "w4a8",
            "awq",
            "gptq",
            "low-bit",
            "bitnet",
            "gguf",
        ],
    ),
    (
        "kernel_compiler",
        "高性能算子与图编译",
        [
            "cuda kernel",
            "triton",
            "cutlass",
            "flashattention",
            "flash-attention",
            "flashinfer",
            "flashmla",
            "tilelang",
            "thunderkittens",
            "kernel fusion",
            "operator fusion",
            "gemm",
            "matmul",
            "cuda graph",
            "torch.compile",
            "mlir",
            "xla",
            "compiler",
        ],
    ),
    (
        "distributed_moe",
        "MoE 与分布式并行通信",
        [
            "moe",
            "mixture of experts",
            "mixture-of-experts",
            "expert parallelism",
            "deepep",
            "all-to-all",
            "nccl",
            "nvshmem",
            "rdma",
            "nvlink",
            "tensor parallelism",
            "pipeline parallelism",
            "sequence parallelism",
            "context parallelism",
        ],
    ),
    (
        "hardware_edge",
        "异构硬件与端侧推理",
        [
            "llama.cpp",
            "ktransformers",
            "edge inference",
            "on-device",
            "mobile inference",
            "cpu-gpu",
            "heterogeneous",
            "npu",
            "asic",
            "fpga",
            "hbm",
            "sram",
            "pim",
            "processing-in-memory",
            "apple silicon",
        ],
    ),
]


def evaluate_relevance(
    title: str,
    summary: str,
    dedicated_source: bool = False,
    custom_keywords: Optional[List[str]] = None,
) -> Tuple[bool, float, str, List[str]]:
    text_title = (title or "").lower()
    text_body = (summary or "").lower()
    combined = f"{text_title}\n{text_body}"

    matched: List[str] = []
    score = 0.0

    for kw, weight in TIER1_SIGNATURES:
        if kw in text_title:
            score += weight * 1.35
            matched.append(kw)
        elif kw in text_body:
            score += weight
            matched.append(kw)

    has_ai_context = any(ctx in combined for ctx in AI_MODEL_CONTEXT_WORDS)
    for kw, weight in TIER2_TERMS:
        if kw in text_title:
            score += weight * (1.2 if has_ai_context else 0.5)
            matched.append(kw)
        elif kw in text_body:
            score += weight * (0.9 if has_ai_context else 0.35)
            matched.append(kw)

    if custom_keywords:
        for ckw in custom_keywords:
            ckw_clean = ckw.strip().lower()
            if ckw_clean and ckw_clean in combined:
                score += 6.0
                matched.append(ckw_clean)

    for noise in NEGATIVE_NOISE_PATTERNS:
        if noise in combined and score < 8.0:
            score -= 5.0

    if dedicated_source:
        score += 5.5

    best_cat_label = "推理系统综合架构"
    best_cat_hits = 0
    for _cat_id, cat_label, rules in SUBCATEGORY_RULES:
        hits = sum(2 if r in text_title else (1 if r in text_body else 0) for r in rules)
        if hits > best_cat_hits:
            best_cat_hits = hits
            best_cat_label = cat_label

    seen = set()
    unique_matched: List[str] = []
    for m in matched:
        if m not in seen:
            seen.add(m)
            unique_matched.append(m)

    threshold = 4.5 if dedicated_source else 5.2
    is_relevant = score >= threshold and (dedicated_source or has_ai_context or score >= 6.0)
    normalized_score = round(min(10.0, max(0.0, score / 2.2)), 2)

    return is_relevant, normalized_score, best_cat_label, unique_matched[:8]


def canonicalize_url(url: str) -> str:
    if not url:
        return ""
    try:
        parsed = urlparse(url.strip())
        netloc = parsed.netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        path = parsed.path.rstrip("/")
        arxiv_id = extract_arxiv_id(url)
        if arxiv_id:
            return f"https://arxiv.org/abs/{arxiv_id}"
        filtered_q = [
            (k, v)
            for k, v in parse_qsl(parsed.query)
            if not k.lower().startswith(("utm_", "ref", "fbclid", "gclid", "source"))
        ]
        query = urlencode(filtered_q)
        return urlunparse(("https", netloc, path, "", query, ""))
    except Exception:
        return url.strip()


ARXIV_ID_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)/|arxiv:)(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)


def extract_arxiv_id(text_or_url: str) -> Optional[str]:
    if not text_or_url:
        return None
    m = ARXIV_ID_RE.search(text_or_url)
    if m:
        return m.group(1)
    return None


def compute_heat_score(metrics: Dict[str, Any], source_type: str, dedicated_source: bool = False) -> float:
    pts = 3.5
    if dedicated_source:
        pts += 2.0
    if source_type == "blog":
        pts += 1.0
    elif source_type == "release":
        pts += 1.2

    hf_upvotes = int(metrics.get("hf_upvotes", 0) or 0)
    hn_points = int(metrics.get("hn_points", 0) or 0)
    reddit_score = int(metrics.get("reddit_score", 0) or 0)
    github_stars = int(metrics.get("github_stars", 0) or 0)
    comments = int(metrics.get("comments", 0) or 0)

    if hf_upvotes > 0:
        pts += min(3.5, math.log1p(hf_upvotes) * 0.9)
    if hn_points > 0:
        pts += min(3.5, math.log1p(hn_points) * 0.75)
    if reddit_score > 0:
        pts += min(2.5, math.log1p(reddit_score) * 0.55)
    if github_stars > 0:
        pts += min(2.0, math.log1p(github_stars) * 0.3)
    if comments > 0:
        pts += min(1.5, math.log1p(comments) * 0.35)

    return round(min(10.0, max(1.0, pts)), 2)
