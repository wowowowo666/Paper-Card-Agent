#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI 文献阅读与知识卡片生成 Agent

功能：
1. 读取 PDF / TXT / MD 文献
2. 自动切分长文献
3. 使用 OpenAI Responses API 生成结构化阅读笔记
4. 汇总为一张“知识卡片”
5. 导出 Markdown、JSON、JSONL、Anki CSV
6. 支持本地知识卡片检索 search
7. 支持基于已生成知识卡片问答 ask

安装：
    pip install -r requirements.txt

环境变量：
    OPENAI_API_KEY="你的 API Key"

示例：
    python paper_card_agent.py ingest ./paper.pdf --out ./kb
    python paper_card_agent.py batch ./papers --out ./kb
    python paper_card_agent.py search "RAG evaluation" --kb ./kb/cards.jsonl
    python paper_card_agent.py ask "这几篇文章对 agent memory 有什么结论？" --kb ./kb/cards.jsonl
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None


DEFAULT_MODEL = os.getenv("PAPER_AGENT_MODEL", "gpt-4.1-mini")
DEFAULT_SYNTHESIS_MODEL = os.getenv("PAPER_AGENT_SYNTHESIS_MODEL", "gpt-4.1")
DEFAULT_CHUNK_SIZE = 12000
DEFAULT_CHUNK_OVERLAP = 800
DEFAULT_TOP_K = 6
SUPPORTED_EXTS = {".pdf", ".txt", ".md", ".markdown"}


@dataclasses.dataclass
class Document:
    path: Path
    title_guess: str
    text: str
    page_count: Optional[int] = None


@dataclasses.dataclass
class Chunk:
    idx: int
    text: str
    start_char: int
    end_char: int


@dataclasses.dataclass
class AgentConfig:
    model: str = DEFAULT_MODEL
    synthesis_model: str = DEFAULT_SYNTHESIS_MODEL
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    temperature: float = 0.2
    language: str = "zh-CN"
    max_retries: int = 3
    sleep_on_retry: float = 2.0


CHUNK_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "section_title",
        "key_points",
        "methods",
        "claims",
        "evidence",
        "limitations",
        "terms",
        "useful_quotes",
    ],
    "properties": {
        "section_title": {"type": "string"},
        "key_points": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 8},
        "methods": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "claims": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "limitations": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "terms": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["term", "definition"],
                "properties": {"term": {"type": "string"}, "definition": {"type": "string"}},
            },
            "maxItems": 10,
        },
        "useful_quotes": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
    },
}

CARD_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "title",
        "authors",
        "year",
        "venue",
        "paper_type",
        "research_question",
        "one_sentence_summary",
        "abstract_summary",
        "core_contributions",
        "methodology",
        "datasets_or_materials",
        "experiments",
        "key_findings",
        "limitations",
        "practical_implications",
        "related_work_keywords",
        "concept_cards",
        "critique",
        "future_work",
        "tags",
        "difficulty",
        "reading_time_minutes",
    ],
    "properties": {
        "title": {"type": "string"},
        "authors": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
        "year": {"type": "string"},
        "venue": {"type": "string"},
        "paper_type": {
            "type": "string",
            "enum": ["empirical", "theoretical", "survey", "system", "benchmark", "position", "unknown"],
        },
        "research_question": {"type": "string"},
        "one_sentence_summary": {"type": "string"},
        "abstract_summary": {"type": "string"},
        "core_contributions": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 8},
        "methodology": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 10},
        "datasets_or_materials": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
        "experiments": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
        "key_findings": {"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 10},
        "limitations": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 10},
        "practical_implications": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 10},
        "related_work_keywords": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
        "concept_cards": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["concept", "definition", "why_it_matters", "example"],
                "properties": {
                    "concept": {"type": "string"},
                    "definition": {"type": "string"},
                    "why_it_matters": {"type": "string"},
                    "example": {"type": "string"},
                },
            },
            "minItems": 3,
            "maxItems": 8,
        },
        "critique": {
            "type": "object",
            "additionalProperties": False,
            "required": ["strengths", "weaknesses", "questions_to_ask"],
            "properties": {
                "strengths": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                "weaknesses": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
                "questions_to_ask": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
            },
        },
        "future_work": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 12},
        "difficulty": {"type": "string", "enum": ["入门", "中等", "困难", "未知"]},
        "reading_time_minutes": {"type": "integer", "minimum": 1, "maximum": 999},
    },
}


def eprint(*args: Any) -> None:
    print(*args, file=sys.stderr)


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def slugify(text: str, max_len: int = 80) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^\w\u4e00-\u9fff\-\s]+", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = text.strip("-")
    return text[:max_len] or "paper"


def stable_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_env() -> None:
    if load_dotenv is not None:
        load_dotenv()


def require_openai_client() -> OpenAI:
    if OpenAI is None:
        raise RuntimeError("未安装 openai。请运行：pip install -r requirements.txt")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("未检测到 OPENAI_API_KEY。请先复制 .env.example 为 .env 并填入 API Key。")
    return OpenAI(api_key=api_key)


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<=[a-zA-Z])-\n(?=[a-zA-Z])", "", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def read_pdf(path: Path) -> Tuple[str, int]:
    if PdfReader is None:
        raise RuntimeError("未安装 pypdf。请运行：pip install -r requirements.txt")
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:
            page_text = f"\n[第 {i + 1} 页提取失败：{exc}]\n"
        pages.append(f"\n\n--- Page {i + 1} ---\n{page_text}")
    return clean_text("\n".join(pages)), len(reader.pages)


def read_text_file(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return clean_text(path.read_text(encoding=enc))
        except UnicodeDecodeError:
            continue
    return clean_text(path.read_text(errors="ignore"))


def load_document(path: Path) -> Document:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    ext = path.suffix.lower()
    if ext == ".pdf":
        text, page_count = read_pdf(path)
    elif ext in {".txt", ".md", ".markdown"}:
        text, page_count = read_text_file(path), None
    else:
        raise ValueError(f"不支持的文件类型：{ext}。支持：{', '.join(sorted(SUPPORTED_EXTS))}")
    if len(text) < 200:
        raise ValueError("文献文本太短，可能是扫描版 PDF 或提取失败。请先 OCR 后再输入文本。")
    return Document(path=path, title_guess=path.stem, text=text, page_count=page_count)


def split_chunks(text: str, chunk_size: int, overlap: int) -> List[Chunk]:
    if chunk_size <= overlap:
        raise ValueError("chunk_size 必须大于 overlap")
    chunks: List[Chunk] = []
    start = 0
    idx = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            paragraph_break = text.rfind("\n\n", start, end)
            sentence_break = max(text.rfind("。", start, end), text.rfind(".", start, end))
            cut = paragraph_break if paragraph_break > start + chunk_size * 0.65 else sentence_break
            if cut > start + chunk_size * 0.55:
                end = cut + 1
        chunk_text = text[start:end].strip()
        if chunk_text:
            chunks.append(Chunk(idx=idx, text=chunk_text, start_char=start, end_char=end))
            idx += 1
        if end >= n:
            break
        start = max(0, end - overlap)
    return chunks


def progress(iterable: Iterable[Any], total: Optional[int] = None, desc: str = "") -> Iterable[Any]:
    if tqdm is not None:
        return tqdm(iterable, total=total, desc=desc)
    return iterable


def extract_json_from_response(response: Any) -> Dict[str, Any]:
    text = getattr(response, "output_text", None)
    if not text:
        parts: List[str] = []
        output = getattr(response, "output", None) or []
        for item in output:
            content = getattr(item, "content", None) or []
            for c in content:
                if getattr(c, "type", None) in {"output_text", "text"}:
                    parts.append(getattr(c, "text", ""))
        text = "".join(parts)
    if not text:
        raise ValueError("模型没有返回文本")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
        if m:
            return json.loads(m.group(1))
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def call_json_schema(
    client: OpenAI,
    *,
    model: str,
    system: str,
    user: str,
    schema_name: str,
    schema: Dict[str, Any],
    temperature: float,
    max_retries: int,
    sleep_on_retry: float,
) -> Dict[str, Any]:
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.responses.create(
                model=model,
                input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                text={"format": {"type": "json_schema", "name": schema_name, "schema": schema, "strict": True}},
                temperature=temperature,
            )
            return extract_json_from_response(response)
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                eprint(f"调用模型失败，第 {attempt}/{max_retries} 次，准备重试：{exc}")
                time.sleep(sleep_on_retry * attempt)
    raise RuntimeError(f"调用模型失败：{last_err}")


class PaperCardAgent:
    def __init__(self, config: AgentConfig) -> None:
        load_env()
        self.config = config
        self.client = require_openai_client()

    def analyze_chunk(self, doc: Document, chunk: Chunk, total_chunks: int) -> Dict[str, Any]:
        system = "你是一个严谨的学术文献阅读助手。不要编造，不确定就写'未在片段中说明'。输出必须是中文 JSON。"
        user = f"""
文献文件名：{doc.path.name}
标题线索：{doc.title_guess}
片段编号：{chunk.idx + 1}/{total_chunks}
字符范围：{chunk.start_char}-{chunk.end_char}

请阅读下面片段，提取：关键点、方法、核心主张、证据、限制、术语定义、可引用短句。
要求：
- 使用 {self.config.language}。
- 只基于片段内容，不要补充外部知识。
- useful_quotes 必须短，尽量不超过 40 个汉字或 35 个英文词。

片段内容：
{chunk.text}
""".strip()
        data = call_json_schema(
            self.client,
            model=self.config.model,
            system=system,
            user=user,
            schema_name="paper_chunk_analysis",
            schema=CHUNK_SCHEMA,
            temperature=self.config.temperature,
            max_retries=self.config.max_retries,
            sleep_on_retry=self.config.sleep_on_retry,
        )
        data["chunk_idx"] = chunk.idx
        data["start_char"] = chunk.start_char
        data["end_char"] = chunk.end_char
        return data

    def synthesize_card(self, doc: Document, chunk_notes: List[Dict[str, Any]]) -> Dict[str, Any]:
        compact_notes = json.dumps(chunk_notes, ensure_ascii=False, indent=2)
        if len(compact_notes) > 110000:
            reduced = []
            for n in chunk_notes:
                reduced.append(
                    {
                        "chunk_idx": n.get("chunk_idx"),
                        "section_title": n.get("section_title"),
                        "key_points": n.get("key_points", [])[:5],
                        "methods": n.get("methods", [])[:5],
                        "claims": n.get("claims", [])[:5],
                        "evidence": n.get("evidence", [])[:5],
                        "limitations": n.get("limitations", [])[:5],
                        "terms": n.get("terms", [])[:5],
                    }
                )
            compact_notes = json.dumps(reduced, ensure_ascii=False, indent=2)

        front_matter = doc.text[:16000]
        back_matter = doc.text[-10000:]
        system = "你是一个专业的 AI 文献阅读与知识管理 Agent。没有证据的信息写'未说明'或'未知'。输出必须是中文 JSON。"
        user = f"""
文献文件名：{doc.path.name}
标题线索：{doc.title_guess}
页数：{doc.page_count or '未知'}
生成时间：{now_iso()}

任务：基于文献首页/开头、结尾，以及分片阅读笔记，生成一张完整知识卡片。

输出要求：
- 使用 {self.config.language}。
- 适合学生、研究者、产品/工程人员复习。
- 不要编造作者、年份、会议；无法确认就写“未知”或“未说明”。
- concept_cards 要像知识卡片：概念、定义、为什么重要、例子。
- critique 要有具体批判，而不是空泛评价。
- tags 用短标签，便于本地搜索。

文献开头：
{front_matter}

文献结尾：
{back_matter}

分片阅读笔记：
{compact_notes}
""".strip()
        card = call_json_schema(
            self.client,
            model=self.config.synthesis_model,
            system=system,
            user=user,
            schema_name="paper_knowledge_card",
            schema=CARD_SCHEMA,
            temperature=self.config.temperature,
            max_retries=self.config.max_retries,
            sleep_on_retry=self.config.sleep_on_retry,
        )
        card["id"] = stable_id(doc.path.name + doc.text[:2000])
        card["source_path"] = str(doc.path)
        card["source_file"] = doc.path.name
        card["page_count"] = doc.page_count
        card["created_at"] = now_iso()
        card["model"] = self.config.model
        card["synthesis_model"] = self.config.synthesis_model
        return card

    def ingest(self, file_path: Path, out_dir: Path) -> Dict[str, Path]:
        doc = load_document(file_path)
        ensure_dir(out_dir)
        chunks = split_chunks(doc.text, self.config.chunk_size, self.config.chunk_overlap)
        eprint(f"已读取：{doc.path.name}，字符数：{len(doc.text)}，切分片段：{len(chunks)}")

        chunk_notes: List[Dict[str, Any]] = []
        for chunk in progress(chunks, total=len(chunks), desc="分析片段"):
            chunk_notes.append(self.analyze_chunk(doc, chunk, len(chunks)))

        eprint("正在综合知识卡片...")
        card = self.synthesize_card(doc, chunk_notes)
        title_slug = slugify(card.get("title") or doc.title_guess)
        paper_dir = out_dir / f"{title_slug}-{card['id']}"
        ensure_dir(paper_dir)

        card_path = paper_dir / "card.json"
        md_path = paper_dir / "card.md"
        notes_path = paper_dir / "chunk_notes.json"
        anki_path = paper_dir / "anki_cards.csv"

        card_path.write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
        notes_path.write_text(json.dumps(chunk_notes, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(render_markdown(card), encoding="utf-8")
        write_anki_csv(card, anki_path)
        append_jsonl(out_dir / "cards.jsonl", card)
        update_index_csv(out_dir / "index.csv", card)

        return {"paper_dir": paper_dir, "card_json": card_path, "card_md": md_path, "chunk_notes": notes_path, "anki_csv": anki_path, "kb_jsonl": out_dir / "cards.jsonl", "index_csv": out_dir / "index.csv"}


def md_list(items: List[str]) -> str:
    if not items:
        return "- 未说明\n"
    return "\n".join(f"- {x}" for x in items) + "\n"


def render_markdown(card: Dict[str, Any]) -> str:
    authors = ", ".join(card.get("authors") or ["未知"])
    tags = " ".join(f"#{t}" for t in card.get("tags", []))
    concept_lines = []
    for i, c in enumerate(card.get("concept_cards", []), 1):
        concept_lines.append(
            f"### {i}. {c.get('concept', '未命名概念')}\n"
            f"**定义**：{c.get('definition', '未说明')}\n\n"
            f"**为什么重要**：{c.get('why_it_matters', '未说明')}\n\n"
            f"**例子**：{c.get('example', '未说明')}\n"
        )
    critique = card.get("critique", {}) or {}
    return f"""# {card.get('title', '未知标题')}

> {card.get('one_sentence_summary', '未说明')}

## 元信息

| 字段 | 内容 |
|---|---|
| 作者 | {authors} |
| 年份 | {card.get('year', '未知')} |
| 发表 venue | {card.get('venue', '未知')} |
| 类型 | {card.get('paper_type', 'unknown')} |
| 难度 | {card.get('difficulty', '未知')} |
| 估计阅读时间 | {card.get('reading_time_minutes', '未知')} 分钟 |
| 来源文件 | {card.get('source_file', '未知')} |
| 生成时间 | {card.get('created_at', '未知')} |

{tags}

## 研究问题

{card.get('research_question', '未说明')}

## 摘要式总结

{card.get('abstract_summary', '未说明')}

## 核心贡献

{md_list(card.get('core_contributions', []))}

## 方法论

{md_list(card.get('methodology', []))}

## 数据集 / 材料

{md_list(card.get('datasets_or_materials', []))}

## 实验 / 评估

{md_list(card.get('experiments', []))}

## 关键发现

{md_list(card.get('key_findings', []))}

## 局限性

{md_list(card.get('limitations', []))}

## 实践启发

{md_list(card.get('practical_implications', []))}

## 相关关键词

{md_list(card.get('related_work_keywords', []))}

## 概念卡片

{chr(10).join(concept_lines) if concept_lines else '未说明'}

## 批判性阅读

### 优点
{md_list(critique.get('strengths', []))}

### 缺点
{md_list(critique.get('weaknesses', []))}

### 追问
{md_list(critique.get('questions_to_ask', []))}

## 后续研究方向

{md_list(card.get('future_work', []))}
"""


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def update_index_csv(path: Path, card: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    exists = path.exists()
    fields = ["id", "title", "authors", "year", "venue", "paper_type", "tags", "source_file", "created_at"]
    row = {
        "id": card.get("id", ""),
        "title": card.get("title", ""),
        "authors": "; ".join(card.get("authors", [])),
        "year": card.get("year", ""),
        "venue": card.get("venue", ""),
        "paper_type": card.get("paper_type", ""),
        "tags": "; ".join(card.get("tags", [])),
        "source_file": card.get("source_file", ""),
        "created_at": card.get("created_at", ""),
    }
    with path.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_anki_csv(card: Dict[str, Any], path: Path) -> None:
    rows: List[Tuple[str, str, str]] = []
    title = card.get("title", "未知标题")
    rows.append((f"{title} 的一句话结论是什么？", card.get("one_sentence_summary", "未说明"), "summary"))
    rows.append((f"{title} 的研究问题是什么？", card.get("research_question", "未说明"), "research_question"))
    for i, item in enumerate(card.get("core_contributions", []), 1):
        rows.append((f"{title} 的核心贡献 {i} 是什么？", item, "contribution"))
    for i, item in enumerate(card.get("key_findings", []), 1):
        rows.append((f"{title} 的关键发现 {i} 是什么？", item, "finding"))
    for c in card.get("concept_cards", []):
        concept = c.get("concept", "概念")
        answer = f"定义：{c.get('definition', '未说明')}\n为什么重要：{c.get('why_it_matters', '未说明')}\n例子：{c.get('example', '未说明')}"
        rows.append((f"什么是 {concept}？", answer, "concept"))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Front", "Back", "Tag"])
        writer.writerows(rows)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"知识库不存在：{path}")
    cards = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                cards.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return cards


def card_to_search_text(card: Dict[str, Any]) -> str:
    parts = [
        card.get("title", ""),
        " ".join(card.get("authors", [])),
        card.get("year", ""),
        card.get("venue", ""),
        card.get("one_sentence_summary", ""),
        card.get("abstract_summary", ""),
        " ".join(card.get("core_contributions", [])),
        " ".join(card.get("methodology", [])),
        " ".join(card.get("key_findings", [])),
        " ".join(card.get("limitations", [])),
        " ".join(card.get("practical_implications", [])),
        " ".join(card.get("related_work_keywords", [])),
        " ".join(card.get("tags", [])),
    ]
    for c in card.get("concept_cards", []):
        parts.extend([c.get("concept", ""), c.get("definition", ""), c.get("why_it_matters", ""), c.get("example", "")])
    return "\n".join(parts)


def tokenize(text: str) -> List[str]:
    text = text.lower()
    english = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_\-]{1,}", text)
    chinese_chars = re.findall(r"[\u4e00-\u9fff]", text)
    chinese_bigrams = ["".join(chinese_chars[i : i + 2]) for i in range(len(chinese_chars) - 1)]
    return english + chinese_bigrams


def search_cards(query: str, cards: List[Dict[str, Any]], top_k: int = DEFAULT_TOP_K) -> List[Tuple[float, Dict[str, Any]]]:
    q_tokens = Counter(tokenize(query))
    if not q_tokens:
        return []
    results: List[Tuple[float, Dict[str, Any]]] = []
    for card in cards:
        text = card_to_search_text(card)
        d_tokens = Counter(tokenize(text))
        score = 0.0
        for tok, qf in q_tokens.items():
            if tok in d_tokens:
                score += qf * (1.0 + min(d_tokens[tok], 6) / 6.0)
        title_tags = f"{card.get('title', '')} {' '.join(card.get('tags', []))}".lower()
        for raw in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_\-]{1,}|[\u4e00-\u9fff]{2,}", query.lower()):
            if raw in title_tags:
                score += 3.0
        if score > 0:
            results.append((score, card))
    results.sort(key=lambda x: x[0], reverse=True)
    return results[:top_k]


def print_search_results(results: List[Tuple[float, Dict[str, Any]]]) -> None:
    if not results:
        print("没有找到相关卡片。")
        return
    for i, (score, card) in enumerate(results, 1):
        print(f"\n[{i}] {card.get('title', '未知标题')}  score={score:.2f}")
        print(f"    年份：{card.get('year', '未知')} | venue：{card.get('venue', '未知')}")
        print(f"    标签：{', '.join(card.get('tags', []))}")
        print(f"    摘要：{card.get('one_sentence_summary', '未说明')}")
        print(f"    来源：{card.get('source_file', '未知')}")


def ask_over_cards(query: str, cards: List[Dict[str, Any]], top_k: int, model: str) -> str:
    load_env()
    client = require_openai_client()
    hits = search_cards(query, cards, top_k=top_k)
    if not hits:
        return "没有找到足够相关的知识卡片，无法回答。"
    context = []
    for score, card in hits:
        context.append(
            {
                "score": score,
                "title": card.get("title"),
                "year": card.get("year"),
                "venue": card.get("venue"),
                "summary": card.get("one_sentence_summary"),
                "contributions": card.get("core_contributions", []),
                "methodology": card.get("methodology", []),
                "findings": card.get("key_findings", []),
                "limitations": card.get("limitations", []),
                "implications": card.get("practical_implications", []),
                "tags": card.get("tags", []),
                "source_file": card.get("source_file"),
            }
        )
    system = "你是一个严谨的文献知识库问答助手。只能基于给定知识卡片回答；不足之处要明确说明。"
    user = f"""
用户问题：{query}

相关知识卡片：
{json.dumps(context, ensure_ascii=False, indent=2)}

请用中文回答：
1. 直接回答问题。
2. 按文献列出依据。
3. 指出不确定或知识库缺失的信息。
""".strip()
    response = client.responses.create(
        model=model,
        input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        temperature=0.2,
    )
    return getattr(response, "output_text", "").strip()


def find_papers(folder: Path, recursive: bool = True) -> List[Path]:
    folder = folder.expanduser().resolve()
    pattern = "**/*" if recursive else "*"
    files = [p for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
    files.sort()
    return files


def cmd_ingest(args: argparse.Namespace) -> None:
    config = AgentConfig(model=args.model, synthesis_model=args.synthesis_model, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap, temperature=args.temperature, language=args.language)
    agent = PaperCardAgent(config)
    outputs = agent.ingest(Path(args.file), Path(args.out))
    print("\n生成完成：")
    for k, v in outputs.items():
        print(f"- {k}: {v}")


def cmd_batch(args: argparse.Namespace) -> None:
    papers = find_papers(Path(args.folder), recursive=not args.no_recursive)
    if not papers:
        print("没有找到 PDF/TXT/MD 文件。")
        return
    config = AgentConfig(model=args.model, synthesis_model=args.synthesis_model, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap, temperature=args.temperature, language=args.language)
    agent = PaperCardAgent(config)
    out = Path(args.out)
    ensure_dir(out)
    print(f"找到 {len(papers)} 个文件。")
    failed: List[Tuple[Path, str]] = []
    for paper in papers:
        print(f"\n=== 处理：{paper.name} ===")
        try:
            outputs = agent.ingest(paper, out)
            print(f"完成：{outputs['card_md']}")
        except Exception as exc:
            failed.append((paper, str(exc)))
            print(f"失败：{paper} -> {exc}")
    if failed:
        print("\n以下文件处理失败：")
        for p, err in failed:
            print(f"- {p}: {err}")


def cmd_search(args: argparse.Namespace) -> None:
    cards = read_jsonl(Path(args.kb))
    print_search_results(search_cards(args.query, cards, top_k=args.top_k))


def cmd_ask(args: argparse.Namespace) -> None:
    cards = read_jsonl(Path(args.kb))
    print(ask_over_cards(args.query, cards, top_k=args.top_k, model=args.model))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="paper_card_agent.py", description="AI 文献阅读与知识卡片生成 Agent", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default=DEFAULT_MODEL, help="分片分析模型")
    common.add_argument("--synthesis-model", default=DEFAULT_SYNTHESIS_MODEL, help="综合知识卡片模型")
    common.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="每个文本片段字符数")
    common.add_argument("--chunk-overlap", type=int, default=DEFAULT_CHUNK_OVERLAP, help="片段重叠字符数")
    common.add_argument("--temperature", type=float, default=0.2, help="模型温度")
    common.add_argument("--language", default="zh-CN", help="输出语言")

    p_ingest = sub.add_parser("ingest", parents=[common], help="处理单篇文献")
    p_ingest.add_argument("file", help="PDF/TXT/MD 文件路径")
    p_ingest.add_argument("--out", default="./kb", help="输出知识库目录")
    p_ingest.set_defaults(func=cmd_ingest)

    p_batch = sub.add_parser("batch", parents=[common], help="批量处理文件夹中的文献")
    p_batch.add_argument("folder", help="文献文件夹")
    p_batch.add_argument("--out", default="./kb", help="输出知识库目录")
    p_batch.add_argument("--no-recursive", action="store_true", help="不递归子文件夹")
    p_batch.set_defaults(func=cmd_batch)

    p_search = sub.add_parser("search", help="检索本地知识卡片")
    p_search.add_argument("query", help="搜索关键词或问题")
    p_search.add_argument("--kb", default="./kb/cards.jsonl", help="知识库 JSONL 路径")
    p_search.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="返回数量")
    p_search.set_defaults(func=cmd_search)

    p_ask = sub.add_parser("ask", help="基于本地知识卡片问答")
    p_ask.add_argument("query", help="你的问题")
    p_ask.add_argument("--kb", default="./kb/cards.jsonl", help="知识库 JSONL 路径")
    p_ask.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="检索卡片数量")
    p_ask.add_argument("--model", default=DEFAULT_MODEL, help="问答模型")
    p_ask.set_defaults(func=cmd_ask)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
