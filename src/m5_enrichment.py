from __future__ import annotations

"""
Module 5: Enrichment Pipeline
==============================
Làm giàu chunks TRƯỚC khi embed: Summarize, HyQA, Contextual Prepend, Auto Metadata.

Test: pytest tests/test_m5.py
"""

import os, sys, json
from dataclasses import dataclass, field
from openai import OpenAI
import config as config

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OPENAI_API_KEY

# Khởi tạo OpenAI Client kết nối qua AntcoAI Gateway
client = OpenAI(
    api_key=config.OPENAI_API_KEY,
    base_url=config.OPENAI_BASE_URL  # Trỏ request về AntcoAI Gateway
)

@dataclass
class EnrichedChunk:
    """Chunk đã được làm giàu."""
    original_text: str
    enriched_text: str
    summary: str
    hypothesis_questions: list[str]
    auto_metadata: dict
    method: str  # "contextual", "summary", "hyqa", "full"


# ─── Technique 1: Chunk Summarization ────────────────────


def summarize_chunk(text: str) -> str:
    """Tạo summary ngắn cho chunk để giảm bớt độ nhiễu (noise) của văn bản gốc."""
    if config.OPENAI_API_KEY:
        try:
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "Tóm tắt đoạn văn sau trong 2-3 câu ngắn gọn bằng tiếng Việt."},
                    {"role": "user", "content": text},
                ],
                max_tokens=150,
                temperature=0.0
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"  ⚠️  OpenAI summarize failed: {e}")
    
    # Extractive fallback (Khi không có API key hoặc lỗi kết nối):
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]
    return ". ".join(sentences[:2]) + "." if sentences else text


# ─── Technique 2: Hypothesis Question-Answer (HyQA) ─────


def generate_hypothesis_questions(text: str, n_questions: int = 3) -> list[str]:
    """Sinh câu hỏi giả định mà chunk có thể trả lời nhằm thu hẹp vocabulary gap khi query."""
    if config.OPENAI_API_KEY:
        try:
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": f"Dựa trên đoạn văn, tạo {n_questions} câu hỏi mà đoạn văn có thể trả lời tốt nhất. Trả về mỗi câu hỏi trên 1 dòng mới, không kèm chữ số thứ tự ở đầu."},
                    {"role": "user", "content": text},
                ],
                max_tokens=200,
                temperature=0.3
            )
            questions = resp.choices[0].message.content.strip().split("\n")
            return [q.strip().lstrip("0123456789.-) ") for q in questions if q.strip()][:n_questions]
        except Exception as e:
            print(f"  ⚠️  OpenAI HyQA failed: {e}")
    
    # Extractive fallback:
    import re
    sentences = [s.strip() for s in re.split(r'[.!?\n]', text) if len(s.strip()) > 10]
    return [f"{s.rstrip('.')}?" for s in sentences[:n_questions]]


# ─── Technique 3: Contextual Prepend ─────────────────────


def contextual_prepend(text: str, document_title: str = "") -> str:
    """Chèn thêm 1 câu bối cảnh vị trí của chunk trong tài liệu lớn (Anthropic Style)."""
    if config.OPENAI_API_KEY:
        try:
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": "Viết đúng 1 câu ngắn gọn mô tả đoạn văn này nằm ở đâu trong tài liệu và nói về chủ đề tổng quan gì. Chỉ trả về duy nhất câu bối cảnh đó."},
                    {"role": "user", "content": f"Tài liệu: {document_title}\n\nĐoạn văn:\n{text}"},
                ],
                max_tokens=80,
                temperature=0.0
            )
            context = resp.choices[0].message.content.strip()
            return f"{context}\n\n{text}"
        except Exception as e:
            print(f"  ⚠️  OpenAI contextual failed: {e}")
    
    # Simple fallback:
    prefix = f"Trích từ {document_title}. " if document_title else ""
    return f"{prefix}{text}"


# ─── Technique 4: Auto Metadata Extraction ──────────────


def extract_metadata(text: str) -> dict:
    """Tự động trích xuất cấu trúc thông tin (topic, entities, category) dưới dạng JSON."""
    if config.OPENAI_API_KEY:
        try:
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": 'Trích xuất metadata từ đoạn văn. BẮT BUỘC trả về đúng định dạng JSON thuần có cấu trúc: {"topic": "...", "entities": ["..."], "category": "policy|hr|it|finance", "language": "vi|en"}'},
                    {"role": "user", "content": text},
                ],
                max_tokens=150,
                response_format={"type": "json_object"},
                temperature=0.0
            )
            return json.loads(resp.choices[0].message.content)
        except Exception as e:
            print(f"  ⚠️  OpenAI metadata failed: {e}")
    
    return {"topic": "general", "entities": [], "category": "policy", "language": "vi"}


# ─── Combined Single-Call Mode (Bonus +2 Điểm) ───────────


def _enrich_single_call(text: str, source: str) -> dict:
    """Gom cả 4 tác vụ Enrichment vào 1 lần gọi API duy nhất để tối ưu chi phí và độ trễ."""
    if config.OPENAI_API_KEY:
        try:
            resp = client.chat.completions.create(
                model=config.LLM_MODEL,
                messages=[
                    {"role": "system", "content": """Phân tích đoạn văn đầu vào và trả về một đối tượng JSON có cấu trúc chính xác như sau:
{
  "summary": "tóm tắt ngắn gọn đoạn văn trong 2-3 câu bằng tiếng Việt",
  "questions": ["câu hỏi giả định 1", "câu hỏi giả định 2", "câu hỏi giả định 3"],
  "context": "1 câu bối cảnh mô tả đoạn văn này nằm ở đâu trong tài liệu và giải quyết ý gì",
  "metadata": {"topic": "chủ đề chính", "entities": ["thực thể 1", "thực thể 2"], "category": "policy|hr|it|finance", "language": "vi|en"}
}"""},
                    {"role": "user", "content": f"Tài liệu gốc: {source}\n\nĐoạn văn cần phân tích:\n{text}"},
                ],
                max_tokens=400,
                response_format={"type": "json_object"},
                temperature=0.2
            )
            return json.loads(resp.choices[0].message.content)
        except Exception as e:
            print(f"  ⚠️  Combined Enrichment API failed: {e}")
            
    # Mẫu trả về trống khi lỗi kết nối để luồng ngoài tự fallback an toàn
    return {}


# ─── Full Enrichment Pipeline ────────────────────────────


def enrich_chunks(
    chunks: list[dict],
    methods: list[str] | None = None,
) -> list[EnrichedChunk]:
    """Chạy enrichment pipeline trên danh sách chunks (Đã cài đặt sẵn cấu trúc)."""
    if methods is None:
        methods = ["combined"]

    use_combined = "combined" in methods
    enriched = []
    
    for i, chunk in enumerate(chunks):
        text = chunk["text"]
        source = chunk.get("metadata", {}).get("source", "")

        if use_combined:
            result = _enrich_single_call(text, source)
            summary = result.get("summary", "")
            questions = result.get("questions", [])
            context_line = result.get("context", "")
            enriched_text = f"{context_line}\n\n{text}" if context_line else text
            auto_meta = result.get("metadata", {})
        else:
            summary = summarize_chunk(text) if "summary" in methods else ""
            questions = generate_hypothesis_questions(text) if "hyqa" in methods else []
            enriched_text = contextual_prepend(text, source) if "contextual" in methods else text
            auto_meta = extract_metadata(text) if "metadata" in methods else {}

        enriched.append(EnrichedChunk(
            original_text=text,
            enriched_text=enriched_text,
            summary=summary,
            hypothesis_questions=questions,
            auto_metadata={**chunk.get("metadata", {}), **auto_meta},
            method="+".join(methods),
        ))

        if (i + 1) % 10 == 0 or (i + 1) == len(chunks):
            print(f"  Enriched {i + 1}/{len(chunks)} chunks...", flush=True)

    return enriched


if __name__ == "__main__":
    sample = "Nhân viên chính thức được nghỉ phép năm 12 ngày làm việc mỗi năm. Số ngày nghỉ phép tăng thêm 1 ngày cho mỗi 5 năm thâm niên công tác."

    print("=== Enrichment Pipeline Demo ===\n")
    print(f"Original: {sample}\n")

    s = summarize_chunk(sample)
    print(f"Summary: {s}\n")

    qs = generate_hypothesis_questions(sample)
    print(f"HyQA questions: {qs}\n")

    ctx = contextual_prepend(sample, "Sổ tay nhân viên VinUni 2024")
    print(f"Contextual: {ctx}\n")

    meta = extract_metadata(sample)
    print(f"Auto metadata: {meta}")