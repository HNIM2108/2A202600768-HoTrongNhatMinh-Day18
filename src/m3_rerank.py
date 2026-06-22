from __future__ import annotations

"""Module 3: Reranking — Cross-encoder top-20 → top-3 + latency benchmark."""

import os, sys, time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RERANK_TOP_K


@dataclass
class RerankResult:
    text: str
    original_score: float
    rerank_score: float
    metadata: dict
    rank: int


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            # 1. Khởi tạo CrossEncoder từ thư viện sentence_transformers theo đúng chỉ dẫn
            from sentence_transformers import CrossEncoder
            # Tải model cấu hình sẵn (mặc định là "BAAI/bge-reranker-v2-m3")
            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        """Rerank documents: top-20 → top-k."""
        # 1. Trả về list rỗng ngay lập tức nếu không có tài liệu đầu vào để xếp hạng
        if not documents: 
            return []
            
        # 2. Gọi hàm nội bộ để load hoặc lấy model đã cache sẵn
        model = self._load_model()
        
        # 3. Tạo các cặp (Query, Document Text) theo đúng định dạng đầu vào của Cross-Encoder
        pairs = [(query, doc["text"]) for doc in documents]
        
        # 4. Dự đoán điểm số tương quan cho tất cả các cặp dữ liệu
        scores = model.predict(pairs)
        
        # 5. Ép kiểu dữ liệu sang dạng danh sách nếu đầu ra trả về một giá trị số đơn lẻ
        if isinstance(scores, (int, float)): 
            scores = [scores]
            
        # 6. Gom cặp điểm số với document tương ứng và tiến hành sắp xếp giảm dần (reverse=True)
        scored = sorted(zip(scores, documents), key=lambda x: x[0], reverse=True)
        
        # 7. Trích xuất top_k phần tử dẫn đầu và đóng gói vào định dạng RerankResult chuẩn
        results = []
        for i, (score, doc) in enumerate(scored[:top_k]):
            # Chú ý bóc tách score cũ từ lớp tìm kiếm trước (gán mặc định 0.0 nếu thiếu)
            original_score = doc.get("score") if doc.get("score") is not None else 0.0
            
            results.append(RerankResult(
                text=doc["text"],
                original_score=float(original_score),
                rerank_score=float(score),
                metadata=doc.get("metadata", {}),
                rank=i
            ))
            
        return results


class FlashrankReranker:
    """Lightweight alternative (<5ms). Optional."""
    def __init__(self):
        self._model = None

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        # TODO (optional): from flashrank import Ranker, RerankRequest
        # model = Ranker(); passages = [{"text": d["text"]} for d in documents]
        # results = model.rerank(RerankRequest(query=query, passages=passages))
        return []


def benchmark_reranker(reranker, query: str, documents: list[dict], n_runs: int = 5) -> dict:
    """Benchmark latency over n_runs. (Đã implement sẵn)"""
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        reranker.rerank(query, documents)
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
    return {"avg_ms": sum(times) / len(times), "min_ms": min(times), "max_ms": max(times)}


if __name__ == "__main__":
    query = "Nhân viên được nghỉ phép bao nhiêu ngày?"
    docs = [
        {"text": "Nhân viên được nghỉ 12 ngày/năm.", "score": 0.8, "metadata": {}},
        {"text": "Mật khẩu thay đổi mỗi 90 ngày.", "score": 0.7, "metadata": {}},
        {"text": "Thời gian thử việc là 60 ngày.", "score": 0.75, "metadata": {}},
    ]
    reranker = CrossEncoderReranker()
    for r in reranker.rerank(query, docs):
        print(f"[{r.rank}] {r.rerank_score:.4f} | {r.text}")
