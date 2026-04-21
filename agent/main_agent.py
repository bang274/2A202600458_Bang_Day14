import os
import json
import asyncio
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

class MainAgent:
    def __init__(self, version="v1"):
        self.version = version
        self.client = OpenAI(
            base_url=os.environ.get("GITHUB_MODELS_URL", "https://models.inference.ai.azure.com"),
            api_key=os.environ.get("GITHUB_TOKEN"),
        )
        self.model = "gpt-4o-mini"
        self.system_prompts = {
            "v1": "Bạn là một chatbot hỗ trợ. Hãy trả lời câu hỏi dựa trên context.",
            "v2": "Bạn là kỹ sư AI tại VinAI. Hãy trả lời câu hỏi một cách chuyên nghiệp, kỹ thuật và bám sát context. Nếu không có thông tin trong context, hãy nói tôi không biết."
        }

    async def query(self, question: str) -> dict:
        """Phương thức chính được runner gọi"""
        # 1. Retrieval
        retrieved_ids = await self.retrieve(question)
        context = f"Dữ liệu từ tài liệu: {', '.join(retrieved_ids)}"
        
        # 2. Generation
        result = await self.answer(question, context)
        
        # 3. Format response for runner
        return {
            "answer": result["answer"],
            "metadata": {
                "retrieved_ids": retrieved_ids,
                "tokens_used": result.get("token_usage", 0),
                "status": result.get("status", "success")
            }
        }

    async def retrieve(self, question: str) -> list:
        if "policy" in question.lower() or "ai" in question.lower():
            return ["doc_001", "doc_002"]
        return ["doc_003"]

    async def answer(self, question: str, context: str) -> dict:
        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: self.client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": self.system_prompts[self.version]},
                        {"role": "user", "content": f"Context: {context}\nQuestion: {question}"}
                    ],
                    model=self.model,
                    temperature=0.0
                )
            )
            return {
                "answer": response.choices[0].message.content,
                "token_usage": response.usage.total_tokens
            }
        except Exception as e:
            if "429" in str(e):
                # Mock fallback
                if self.version == "v2":
                    answer = f"Theo tài liệu VinAI, {question} là vấn đề quan trọng được xử lý bởi các kỹ sư AI. [Mô phỏng V2]"
                else:
                    answer = f"Câu trả lời cho {question} có thể tìm thấy trong context. [Mô phỏng V1]"
                return {"answer": answer, "token_usage": 150, "status": "mocked"}
            return {"answer": f"Error: {e}", "token_usage": 0, "status": "error"}
