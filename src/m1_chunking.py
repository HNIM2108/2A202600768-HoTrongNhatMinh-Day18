from __future__ import annotations

"""
Module 1: Advanced Chunking Strategies
=======================================
Implement semantic, hierarchical, và structure-aware chunking.
So sánh với basic chunking (baseline) để thấy improvement.

Test: pytest tests/test_m1.py
"""

import os, sys, glob, re
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (DATA_DIR, HIERARCHICAL_PARENT_SIZE, HIERARCHICAL_CHILD_SIZE,
                    SEMANTIC_THRESHOLD)


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    parent_id: str | None = None


def _extract_pdf_text(path: str) -> str:
    """Extract text layer từ PDF. Trả về "" nếu PDF là scan ảnh (không có text)."""
    from pypdf import PdfReader

    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Load tất cả markdown và PDF (có text layer) từ data/. (Đã implement sẵn)

    - .md: đọc trực tiếp.
    - .pdf: trích text layer bằng pypdf. PDF scan ảnh (không có text) bị bỏ qua
      kèm cảnh báo — RAG text-based không xử lý được scan nếu chưa OCR.
    """
    docs = []
    for fp in sorted(glob.glob(os.path.join(data_dir, "*.md"))):
        with open(fp, encoding="utf-8") as f:
            docs.append({"text": f.read(), "metadata": {"source": os.path.basename(fp)}})

    for fp in sorted(glob.glob(os.path.join(data_dir, "*.pdf"))):
        text = _extract_pdf_text(fp)
        if text:
            docs.append({"text": text, "metadata": {"source": os.path.basename(fp)}})
        else:
            print(f"  ⚠️  Bỏ qua {os.path.basename(fp)}: PDF scan ảnh, không có text layer (cần OCR).")

    return docs


# ─── Baseline: Basic Chunking (để so sánh) ──────────────


def chunk_basic(text: str, chunk_size: int = 500, metadata: dict | None = None) -> list[Chunk]:
    """
    Basic chunking: split theo paragraph (\\n\\n).
    Đây là baseline — KHÔNG phải mục tiêu của module này.
    (Đã implement sẵn)
    """
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for i, para in enumerate(paragraphs):
        if len(current) + len(para) > chunk_size and current:
            chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
            current = ""
        current += para + "\n\n"
    if current.strip():
        chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
    return chunks


# ─── Strategy 1: Semantic Chunking ───────────────────────


def chunk_semantic(text: str, threshold: float = SEMANTIC_THRESHOLD,
                   metadata: dict | None = None) -> list[Chunk]:
    """
    Split text by sentence similarity — nhóm câu cùng chủ đề.
    Tốt hơn basic vì không cắt giữa ý.
    """
    from sentence_transformers import SentenceTransformer
    from numpy import dot
    from numpy.linalg import norm

    metadata = metadata or {}
    
    # 3. Tách văn bản thành các câu dựa trên regex của đề bài
    sentences = re.split(r'(?<=[.!?])\s+|\n\n', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if not sentences:
        return []

    # 4. Khởi tạo model embedding cục bộ
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(sentences)
    
    chunks = []
    current_group = [sentences[0]]
    current_embedding = embeddings[0]

    # 6. Duyệt từ câu thứ 2 trở đi để so sánh độ tương đồng với câu liền trước
    for i in range(1, len(sentences)):
        prev_emb = embeddings[i - 1]
        curr_emb = embeddings[i]
        
        # 5. Công thức tính Cosine Similarity toán học theo đề bài
        similarity = dot(prev_emb, curr_emb) / (norm(prev_emb) * norm(curr_emb) + 1e-9)
        
        if similarity < threshold:
            # Lưu nhóm câu hiện tại thành một Chunk
            joined_text = " ".join(current_group).strip()
            chunks.append(Chunk(
                text=joined_text, 
                metadata={**metadata, "chunk_index": len(chunks), "strategy": "semantic"}
            ))
            current_group = [sentences[i]]
        else:
            current_group.append(sentences[i])
            
    # Thêm nhóm câu cuối cùng còn sót lại
    if current_group:
        joined_text = " ".join(current_group).strip()
        chunks.append(Chunk(
            text=joined_text, 
            metadata={**metadata, "chunk_index": len(chunks), "strategy": "semantic"}
        ))
        
    return chunks


# ─── Strategy 2: Hierarchical Chunking ──────────────────


def chunk_hierarchical(text: str, parent_size: int = HIERARCHICAL_PARENT_SIZE,
                       child_size: int = HIERARCHICAL_CHILD_SIZE,
                       metadata: dict | None = None) -> tuple[list[Chunk], list[Chunk]]:
    """
    Parent-child hierarchy: retrieve child (precision) → return parent (context).
    Đây là default recommendation cho production RAG.
    """
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    
    parents = []
    children = []
    
    # 3. Gộp các paragraph thành các parent chunks (mỗi parent ≤ parent_size ký tự)
    current_parent_text = ""
    parent_texts = []
    
    for para in paragraphs:
        if len(current_parent_text) + len(para) + 2 > parent_size and current_parent_text:
            parent_texts.append(current_parent_text.strip())
            current_parent_text = ""
        current_parent_text += para + "\n\n"
        
    if current_parent_text.strip():
        parent_texts.append(current_parent_text.strip())
        
    # Tạo đối tượng Chunk cho các Parent và băm nhỏ xuống Child tương ứng
    for p_idx, p_text in enumerate(parent_texts):
        pid = f"parent_{len(parents)}"
        parents.append(Chunk(
            text=p_text, 
            metadata={**metadata, "chunk_type": "parent", "parent_id": pid, "chunk_index": p_idx}
        ))
        
        # 4. Chia nhỏ khối parent hiện tại thành các children chunks (mỗi child ≤ child_size ký tự)
        # Sử dụng phương pháp sliding window hoặc split theo từ/ký tự thô đảm bảo ≤ child_size
        current_child_text = ""
        words = p_text.split(" ")
        parent_children_texts = []
        
        for word in words:
            if len(current_child_text) + len(word) + 1 > child_size and current_child_text:
                parent_children_texts.append(current_child_text.strip())
                current_child_text = ""
            current_child_text += word + " "
            
        if current_child_text.strip():
            parent_children_texts.append(current_child_text.strip())
            
        # Thêm các child chunk vào danh sách tổng kèm theo liên kết parent_id
        for c_idx, c_text in enumerate(parent_children_texts):
            children.append(Chunk(
                text=c_text,
                metadata={**metadata, "chunk_type": "child", "chunk_index": len(children)},
                parent_id=pid
            ))
            
    return (parents, children)


# ─── Strategy 3: Structure-Aware Chunking ────────────────


def chunk_structure_aware(text: str, metadata: dict | None = None) -> list[Chunk]:
    """
    Parse markdown headers → chunk theo logical structure.
    Giữ nguyên tables, code blocks, lists — không cắt giữa chừng.
    """
    metadata = metadata or {}
    # 2. Tách text theo các dòng tiêu đề Markdown từ H1 đến H3
    parts = re.split(r'(^#{1,3}\s+.+$)', text, flags=re.MULTILINE)
    
    chunks = []
    current_header = "Intro"  # Bối cảnh mặc định ban đầu khi chưa gặp Header nào
    current_content = ""
    
    # 3. Duyệt qua các phần tử sau khi split
    for part in parts:
        if not part:
            continue
        # Nếu phần này khớp cấu trúc của một Header
        if re.match(r'^#{1,3}\s+', part):
            if current_content.strip():
                # Tạo chunk cho khối content của header trước đó
                full_text = f"{current_header}\n{current_content.strip()}" if current_header else current_content.strip()
                chunks.append(Chunk(
                    text=full_text,
                    metadata={**metadata, "section": current_header, "strategy": "structure", "chunk_index": len(chunks)}
                ))
            current_header = part.strip()
            current_content = ""
        else:
            current_content += part

    # Thêm section cuối cùng của văn bản
    if current_content.strip():
        full_text = f"{current_header}\n{current_content.strip()}" if current_header else current_content.strip()
        chunks.append(Chunk(
            text=full_text,
            metadata={**metadata, "section": current_header, "strategy": "structure", "chunk_index": len(chunks)}
        ))
        
    return chunks


# ─── A/B Test: Compare All Strategies ────────────────────


def compare_strategies(documents: list[dict]) -> dict:
    """
    Run all strategies on documents and compare.
    (Đã implement sẵn — sẽ hoạt động khi bạn implement 3 strategies ở trên)
    """
    def _stats(chunk_list):
        lengths = [len(c.text) for c in chunk_list]
        if not lengths:
            return {"count": 0, "avg_len": 0, "min_len": 0, "max_len": 0}
        return {
            "count": len(lengths),
            "avg_len": round(sum(lengths) / len(lengths)),
            "min_len": min(lengths),
            "max_len": max(lengths),
        }

    all_text = "\n\n".join(d["text"] for d in documents)
    meta = {"source": "all"}

    basic = chunk_basic(all_text, metadata=meta)
    semantic = chunk_semantic(all_text, metadata=meta)
    parents, children = chunk_hierarchical(all_text, metadata=meta)
    structure = chunk_structure_aware(all_text, metadata=meta)

    results = {
        "basic": _stats(basic),
        "semantic": _stats(semantic),
        "hierarchical": {**_stats(children), "parents": len(parents)},
        "structure": _stats(structure),
    }

    print(f"{'Strategy':<15} {'Chunks':>7} {'Avg':>5} {'Min':>5} {'Max':>5}")
    for name, s in results.items():
        print(f"{name:<15} {s['count']:>7} {s['avg_len']:>5} {s['min_len']:>5} {s['max_len']:>5}")

    return results


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    results = compare_strategies(docs)
    for name, stats in results.items():
        print(f"  {name}: {stats}")
