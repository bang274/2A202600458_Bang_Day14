import asyncio
import time
from typing import List, Dict
from tqdm import tqdm

class BenchmarkRunner:
    def __init__(self, agent, evaluator, judge):
        self.agent = agent
        self.evaluator = evaluator
        self.judge = judge

    async def run_single_test(self, test_case: Dict) -> Dict:
        start_time = time.perf_counter()
        
        try:
            # 1. Gọi Agent
            response = await self.agent.query(test_case["question"])
            latency = time.perf_counter() - start_time
            
            # 2. Chạy RAG Evaluation (Hit Rate, MRR)
            # Giả lập retrieved_ids từ agent response
            retrieved_ids = response.get("metadata", {}).get("retrieved_ids", ["doc_001"])
            
            # 3. Chạy Multi-Judge
            judge_result = await self.judge.evaluate_multi_judge(
                test_case["question"], 
                response["answer"], 
                test_case["expected_answer"]
            )
            
            # Thêm metrics retrieval vào kết quả
            hit_rate = self.evaluator.calculate_hit_rate(
                test_case.get("expected_retrieval_ids", []),
                retrieved_ids
            )
            mrr = self.evaluator.calculate_mrr(
                test_case.get("expected_retrieval_ids", []),
                retrieved_ids
            )

            return {
                "test_case": test_case["question"],
                "agent_response": response["answer"],
                "latency": latency,
                "token_usage": response.get("metadata", {}).get("tokens_used", 0),
                "retrieval": {"hit_rate": hit_rate, "mrr": mrr},
                "judge": judge_result,
                "status": "fail" if judge_result["final_score"] < 3 else "pass",
                "expected_retrieval_ids": test_case.get("expected_retrieval_ids", []),
                "retrieved_ids": retrieved_ids
            }
        except Exception as e:
            print(f"❌ Lỗi khi chạy test case: {e}")
            return {
                "test_case": test_case["question"],
                "status": "error",
                "error": str(e)
            }

    async def run_all(self, dataset: List[Dict], batch_size: int = 5) -> List[Dict]:
        """
        Chạy song song bằng asyncio.gather với tqdm progress bar.
        """
        results = []
        pbar = tqdm(total=len(dataset), desc="Running Benchmark")
        
        for i in range(0, len(dataset), batch_size):
            batch = dataset[i : i + batch_size]
            tasks = [self.run_single_test(case) for case in batch]
            batch_results = await asyncio.gather(*tasks)
            results.extend(batch_results)
            pbar.update(len(batch))
            
            # Throttling để tránh Rate Limit của GitHub Models
            await asyncio.sleep(2)
            
        pbar.close()
        return results
