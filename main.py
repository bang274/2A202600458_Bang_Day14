import asyncio
import json
import os
import time
from engine.runner import BenchmarkRunner
from engine.retrieval_eval import RetrievalEvaluator
from engine.llm_judge import LLMJudge
from agent.main_agent import MainAgent

async def run_benchmark_with_results(agent_version: str):
    print(f"\n🚀 Khởi động Benchmark cho {agent_version}...")

    if not os.path.exists("data/golden_set.jsonl"):
        print("❌ Thiếu data/golden_set.jsonl. Hãy chạy 'python data/synthetic_gen.py' trước.")
        return None, None

    with open("data/golden_set.jsonl", "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()][:50]

    if not dataset:
        print("❌ File data/golden_set.jsonl rỗng. Hãy tạo ít nhất 1 test case.")
        return None, None

    agent = MainAgent(version=agent_version.split("_")[-1].lower())
    evaluator = RetrievalEvaluator()
    judge = LLMJudge()
    
    runner = BenchmarkRunner(agent, evaluator, judge)
    results = await runner.run_all(dataset, batch_size=2)

    total = len(results)
    successful_results = [r for r in results if r.get("status") != "error"]
    total_tokens = sum(r.get("token_usage", 0) for r in successful_results)
    avg_latency = sum(r.get("latency", 0) for r in successful_results) / len(successful_results)
    
    # Giả lập chi phí: $0.15 / 1M tokens cho gpt-4o-mini
    estimated_cost = (total_tokens / 1_000_000) * 0.15

    summary = {
        "metadata": {
            "version": agent_version, 
            "total_cases": total, 
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "estimated_cost_usd": estimated_cost
        },
        "metrics": {
            "avg_score": sum(r["judge"]["final_score"] for r in successful_results) / len(successful_results),
            "hit_rate": sum(r["retrieval"]["hit_rate"] for r in successful_results) / len(successful_results),
            "agreement_rate": sum(r["judge"]["agreement_rate"] for r in successful_results) / len(successful_results),
            "avg_latency": avg_latency,
            "total_tokens": total_tokens
        }
    }
    return results, summary

async def main():
    # 1. Run Baseline (V1)
    results_v1, summary_v1 = await run_benchmark_with_results("Agent_V1")
    
    # 2. Run Optimized (V2)
    results_v2, summary_v2 = await run_benchmark_with_results("Agent_V2")
    
    if not summary_v1 or not summary_v2:
        print("❌ Không thể chạy Benchmark. Kiểm tra lại data/golden_set.jsonl.")
        return

    print("\n📊 --- KẾT QUẢ SO SÁNH (REGRESSION) ---")
    score_delta = summary_v2["metrics"]["avg_score"] - summary_v1["metrics"]["avg_score"]
    retrieval_delta = summary_v2["metrics"]["hit_rate"] - summary_v1["metrics"]["hit_rate"]
    
    print(f"V1 Avg Score: {summary_v1['metrics']['avg_score']:.2f} | Hit Rate: {summary_v1['metrics']['hit_rate']:.2%}")
    print(f"V2 Avg Score: {summary_v2['metrics']['avg_score']:.2f} | Hit Rate: {summary_v2['metrics']['hit_rate']:.2%}")
    print(f"Delta Score: {'+' if score_delta >= 0 else ''}{score_delta:.2f}")
    print(f"Delta Retrieval: {'+' if retrieval_delta >= 0 else ''}{retrieval_delta:.2%}")

    # Exporting
    os.makedirs("reports", exist_ok=True)
    
    decision = "APPROVE" if (score_delta >= 0 and summary_v2["metrics"]["avg_score"] >= 3.5) else "BLOCK"
    
    full_summary = {
        "metadata": {
            "version": "Agent_V2",
            "total": summary_v2["metadata"]["total_cases"],
            "timestamp": summary_v2["metadata"]["timestamp"]
        },
        "metrics": summary_v2["metrics"],
        "regression": {
            "v1": summary_v1,
            "v2": summary_v2,
            "comparison": {
                "score_delta": score_delta,
                "retrieval_delta": retrieval_delta
            },
            "decision": decision
        }
    }
    
    with open("reports/summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)
        
    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results_v2, f, ensure_ascii=False, indent=2)

    # Release Gate Logic
    if score_delta >= 0 and summary_v2["metrics"]["avg_score"] >= 3.5:
        print("\n✅ QUYẾT ĐỊNH: CHẤP NHẬN BẢN CẬP NHẬT (APPROVE)")
    else:
        print("\n❌ QUYẾT ĐỊNH: TỪ CHỐI (BLOCK RELEASE) - Chất lượng giảm hoặc không đạt ngưỡng.")

if __name__ == "__main__":
    asyncio.run(main())
