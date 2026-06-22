from __future__ import annotations

"""Module 4: RAGAS Evaluation — 4 metrics + failure analysis."""

import os, sys, json
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TEST_SET_PATH
from langchain_openai import ChatOpenAI
from ragas import evaluate
import config as config
import os, sys, json
import pandas as pd
from datasets import Dataset
import config as config

eval_llm = ChatOpenAI(
    api_key=config.OPENAI_API_KEY,
    base_url=config.OPENAI_BASE_URL,
    model=config.LLM_MODEL,  # Đồng bộ hoàn toàn hệ thống
    temperature=0.0
)

@dataclass
class EvalResult:
    question: str
    answer: str
    contexts: list[str]
    ground_truth: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float


def load_test_set(path: str = TEST_SET_PATH) -> list[dict]:
    """Load test set from JSON. (Đã implement sẵn)"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_ragas(questions: list[str], answers: list[str], contexts: list[list[str]], ground_truths: list[str]) -> dict:
    """Evaluate sử dụng RAGAS thông qua AntcoAI Gateway."""
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper  # Import wrapper đồng bộ của Ragas
    
    # Đóng gói dữ liệu đầu vào thành Dataset
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths
    }
    dataset = Dataset.from_dict(data)
    
    # 1. Khởi tạo ChatOpenAI trỏ về AntcoAI Gateway
    openai_model = ChatOpenAI(
        api_key=config.OPENAI_API_KEY,
        base_url=config.OPENAI_BASE_URL,
        model=config.LLM_MODEL,
        temperature=0.0
    )
    
    # 2. Bọc openai_model bằng LangchainLLMWrapper để tương thích hoàn toàn với hệ thống Ragas mới
    eval_llm = LangchainLLMWrapper(openai_model)
    
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    for metric in metrics:
        metric.llm = eval_llm

    try:
        # Thực thi chấm điểm tập dữ liệu
        result = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=eval_llm
        )
        return dict(result)
    except Exception as e:
        print(f"  ❌ Lỗi khi chấm điểm RAGAS: {e}")
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0
        }

def failure_analysis(results: list, bottom_n: int = 5) -> list[dict]:
    """Tìm ra Top-N câu hỏi có điểm số thấp nhất từ list đối tượng kết quả."""
    
    # Hàm tính điểm trung bình để xếp hạng mức độ lỗi của câu hỏi
    def get_avg_score(item):
        f = getattr(item, "faithfulness", 0.0) or 0.0
        ar = getattr(item, "answer_relevancy", 0.0) or 0.0
        cp = getattr(item, "context_precision", 0.0) or 0.0
        cr = getattr(item, "context_recall", 0.0) or 0.0
        return (f + ar + cp + cr) / 4.0

    # Sắp xếp danh sách kết quả tăng dần theo điểm trung bình (Điểm thấp nhất đứng đầu)
    sorted_results = sorted(results, key=get_avg_score)
    worst_cases = sorted_results[:bottom_n]
    
    analysis_list = []
    for row in worst_cases:
        # Bóc tách an toàn các trường dữ liệu bằng hàm getattr dự phòng trường hợp thiếu thuộc tính
        question = getattr(row, "question", "")
        f_score = getattr(row, "faithfulness", 0.0) or 0.0
        ar_score = getattr(row, "answer_relevancy", 0.0) or 0.0
        cp_score = getattr(row, "context_precision", 0.0) or 0.0
        cr_score = getattr(row, "context_recall", 0.0) or 0.0
        
        # Cây chẩn đoán lỗi (Diagnostic Tree Mapping)
        if cp_score < 0.5 or cr_score < 0.5:
            diagnosis = "Retrieval Failure: Hệ thống tìm kiếm lấy sai tài liệu hoặc thiếu ngữ cảnh nền để trả lời."
            suggested_fix = "Nên tối ưu hóa lại tham số chunk_size ở Module 1 hoặc tăng trọng số Dense Search ở Module 2."
        elif f_score < 0.5:
            diagnosis = "Generation Failure (Hallucination): LLM tự bịa ra thông tin không có trong tài liệu bối cảnh."
            suggested_fix = "Cần bổ sung kỹ thuật Enrichment (Module 5) hoặc tối ưu hóa Prompt System câu lệnh của LLM."
        else:
            diagnosis = "Answer Relevancy Failure: Câu trả lời bị lan man, đi lệch trọng tâm câu hỏi của người dùng."
            suggested_fix = "Nên bổ sung kỹ thuật sinh câu hỏi giả định (HyQA) ở Module 5 hoặc sử dụng Reranker mạnh hơn."
            
        analysis_list.append({
            "question": question,
            "diagnosis": diagnosis,
            "suggested_fix": suggested_fix,
            "scores": {
                "faithfulness": float(f_score),
                "answer_relevancy": float(ar_score),
                "context_precision": float(cp_score),
                "context_recall": float(cr_score)
            }
        })
        
    return analysis_list


def save_report(results: dict, failures: list[dict], path: str = "ragas_report.json"):
    """Save evaluation report to JSON. (Đã implement sẵn)"""
    report = {
        "aggregate": {k: v for k, v in results.items() if k != "per_question"},
        "num_questions": len(results.get("per_question", [])),
        "failures": failures,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Report saved to {path}")


if __name__ == "__main__":
    test_set = load_test_set()
    print(f"Loaded {len(test_set)} test questions")
    print("Run pipeline.py first to generate answers, then call evaluate_ragas().")
