import json
import asyncio
import os
from typing import List, Dict
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Initialize OpenAI client for GitHub Models
client = OpenAI(
    base_url=os.environ.get("GITHUB_MODELS_URL", "https://models.inference.ai.azure.com"),
    api_key=os.environ.get("GITHUB_TOKEN"),
)

async def generate_qa_from_text(text: str, num_pairs: int = 50) -> List[Dict]:
    """
    Sử dụng GitHub Models (GPT-4o-mini) để tạo các cặp (Question, Expected Answer, Context, Expected Retrieval IDs)
    """
    print(f"🚀 Đang tạo {num_pairs} test cases từ Knowledge Base...")
    
    prompt = f"""
    Dựa vào Knowledge Base sau:
    {text}
    
    Hãy tạo đúng 60 test cases cho hệ thống RAG. 
    Trả về một JSON object duy nhất có key là 'test_cases', chứa list các object.
    Mỗi object gồm:
    - question: Câu hỏi.
    - expected_answer: Trình bày chi tiết dựa theo policy.
    - context: Đoạn văn bản liên quan từ KB.
    - expected_retrieval_ids: List ID của document liên quan (ví dụ: ["doc_001"]).
    - metadata: {{'difficulty': 'easy/medium/hard', 'type': 'fact-check/reasoning/adversarial'}}.
    
    Yêu cầu:
    - 70% fact-check, 20% reasoning, 10% adversarial.
    - Các ID tài liệu giả định từ 'doc_001' đến 'doc_007' tương ứng với 7 section trong KB.
    """

    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "Bạn là một AI Engineer chuyên về Benchmarking & Evaluation. Bạn luôn trả về JSON object chính xác."},
                {"role": "user", "content": prompt}
            ],
            model="gpt-4o-mini",
            response_format={"type": "json_object"}
        )
        
        content = response.choices[0].message.content
        data = json.loads(content)
        return data.get("test_cases", [])
    except Exception as e:
        print(f"❌ Lỗi khi gọi API: {e}")
        return []

async def main():
    kb_path = os.path.join(os.path.dirname(__file__), "kb.txt")
    if not os.path.exists(kb_path):
        print("❌ Không tìm thấy data/kb.txt")
        return

    with open(kb_path, "r", encoding="utf-8") as f:
        kb_text = f.read()

    qa_pairs = await generate_qa_from_text(kb_text, num_pairs=50)
    
    if not qa_pairs:
        print("⚠️ Không tạo được dữ liệu. Đang sử dụng dữ liệu mẫu...")
    # Chạy 2 batch để đảm bảo đủ 60 cases (tránh giới hạn output token)
    print("🚀 Đang khởi tạo 2 batches tạo dữ liệu...")
    results_batch1 = await generate_qa_from_text(kb_text, num_pairs=30)
    results_batch2 = await generate_qa_from_text(kb_text, num_pairs=30)
    
    all_results = results_batch1 + results_batch2
    
    output_path = "data/golden_set.jsonl"
    with open(output_path, "w", encoding="utf-8") as f:
        for item in all_results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ Hoàn thành! Đã lưu {len(all_results)} cases vào {os.path.abspath(output_path)}")

if __name__ == "__main__":
    asyncio.run(main())
