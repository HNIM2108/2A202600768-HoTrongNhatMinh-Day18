from __future__ import annotations

"""Module 2: Hybrid Search — BM25 (Vietnamese) + Dense + RRF."""

import os, sys
from dataclasses import dataclass

os.environ["HF_TRUST_REMOTE_CODE"] = "True"
os.environ["TRANSFORMERS_ALLOW_FORCE_UNSAFE_TORCH_LOAD"] = "1"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (QDRANT_HOST, QDRANT_PORT, COLLECTION_NAME, EMBEDDING_MODEL,
                    EMBEDDING_DIM, BM25_TOP_K, DENSE_TOP_K, HYBRID_TOP_K)


@dataclass
class SearchResult:
    text: str
    score: float
    metadata: dict
    method: str  # "bm25", "dense", "hybrid"


def segment_vietnamese(text: str) -> str:
    """Segment Vietnamese text into words."""
    from underthesea import word_tokenize
    # 2. Sử dụng định dạng "text" để underthesea tự động nối từ ghép bằng gạch dưới "_"
    segmented = word_tokenize(text, format="text")
    # 3. Replace "_" thành khoảng trắng để BM25 split(" ") không bị lệch từ đơn/từ ghép
    return segmented.replace("_", " ")


class BM25Search:
    def __init__(self):
        self.corpus_tokens = []
        self.documents = []
        self.bm25 = None

    def index(self, chunks: list[dict]) -> None:
        """Build BM25 index from chunks."""
        from rank_bm25 import BM25Okapi
        
        self.documents = chunks
        self.corpus_tokens = []
        
        # Tạo danh sách token đã tách từ cho từng chunk dữ liệu đầu vào
        for chunk in chunks:
            tokenized = segment_vietnamese(chunk["text"]).split()
            self.corpus_tokens.append(tokenized)
            
        # 4. Khởi tạo thuật toán BM25Okapi truyền tập token corpus vào
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def search(self, query: str, top_k: int = BM25_TOP_K) -> list[SearchResult]:
        """Search using BM25."""
        if self.bm25 is None: 
            return []
            
        # Tách từ cho câu query tương đương cách làm với corpus
        tokenized_query = segment_vietnamese(query).split()
        scores = self.bm25.get_scores(tokenized_query)
        
        # 4. Lấy danh sách các index có score cao nhất sắp xếp giảm dần
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results = []
        for idx in top_indices:
            # Lọc các tài liệu có score > 0 để loại trừ các chunk hoàn toàn không khớp từ khóa
            if scores[idx] > 0:
                chunk = self.documents[idx]
                results.append(SearchResult(
                    text=chunk["text"],
                    score=float(scores[idx]),
                    metadata=chunk.get("metadata", {}),
                    method="bm25"
                ))
        return results


class DenseSearch:
    def __init__(self):
        from qdrant_client import QdrantClient
        self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        self._encoder = None

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer
            # Đưa về dạng mặc định sạch sẽ
            self._encoder = SentenceTransformer(EMBEDDING_MODEL)
        return self._encoder

    def index(self, chunks: list[dict], collection: str = COLLECTION_NAME) -> None:
        """Index chunks into Qdrant."""
        from qdrant_client.models import Distance, VectorParams, PointStruct
        
        # 2. Khởi tạo lại collection trong DB Qdrant cục bộ, sử dụng khoảng cách COSINE
        self.client.recreate_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)
        )
        
        texts = [c["text"] for c in chunks]
        vectors = self._get_encoder().encode(texts, show_progress_bar=True)
        
        # 5. Tạo danh sách các PointStruct truyền vào Qdrant payload
        points = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            points.append(PointStruct(
                id=i,
                vector=vector.tolist(),
                payload={
                    **chunk.get("metadata", {}),
                    "text": chunk["text"]
                }
            ))
            
        # 6. Đẩy toàn bộ điểm vector vào database
        self.client.upsert(collection_name=collection, points=points)

    def search(self, query: str, top_k: int = DENSE_TOP_K, collection: str = COLLECTION_NAME) -> list[SearchResult]:
        """Search using dense vectors."""
        query_vector = self._get_encoder().encode(query).tolist()
        
        # 2. Sử dụng hàm tương tác query_points mới theo chuẩn thư viện qdrant-client hiện hành
        response = self.client.query_points(
            collection_name=collection,
            query=query_vector,
            limit=top_k
        )
        
        # 3. Chuyển đổi payload nhận về từ DB thành định dạng SearchResult chuẩn của bài lab
        return [
            SearchResult(
                text=pt.payload["text"],
                score=pt.score,
                metadata=pt.payload,
                method="dense"
            )
            for pt in response.points
        ]


def reciprocal_rank_fusion(results_list: list[list[SearchResult]], k: int = 60,
                           top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
    """Merge ranked lists using RRF: score(d) = Σ 1/(k + rank)."""
    rrf_scores = {}  # Lưu trữ map: text → {"score": float, "result": SearchResult}
    
    # Duyệt qua từng danh sách kết quả (BM25 list và Dense list)
    for result_list in results_list:
        for rank, result in enumerate(result_list):
            if result.text not in rrf_scores:
                rrf_scores[result.text] = {"score": 0.0, "result": result}
            # 2. Tính toán điểm cộng dồn dựa trên vị trí xếp hạng (rank bắt đầu từ 0 nên cộng 1)
            rrf_scores[result.text]["score"] += 1.0 / (k + rank + 1)
            
    # 3. Sắp xếp lại danh sách theo thứ tự score RRF giảm dần
    sorted_rrf = sorted(rrf_scores.values(), key=lambda x: x["score"], reverse=True)[:top_k]
    
    # 4. Tạo kết quả trả về, cập nhật nhãn phương thức sang "hybrid"
    return [
        SearchResult(
            text=item["result"].text,
            score=item["score"],
            metadata=item["result"].metadata,
            method="hybrid"
        )
        for item in sorted_rrf
    ]


class HybridSearch:
    """Combines BM25 + Dense + RRF. (Đã implement sẵn — dùng classes ở trên)"""
    def __init__(self):
        self.bm25 = BM25Search()
        self.dense = DenseSearch()

    def index(self, chunks: list[dict]) -> None:
        self.bm25.index(chunks)
        self.dense.index(chunks)

    def search(self, query: str, top_k: int = HYBRID_TOP_K) -> list[SearchResult]:
        bm25_results = self.bm25.search(query, top_k=BM25_TOP_K)
        dense_results = self.dense.search(query, top_k=DENSE_TOP_K)
        return reciprocal_rank_fusion([bm25_results, dense_results], top_k=top_k)


if __name__ == "__main__":
    print(f"Original:  Nhân viên được nghỉ phép năm")
    print(f"Segmented: {segment_vietnamese('Nhân viên được nghỉ phép năm')}")
