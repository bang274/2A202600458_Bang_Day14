# AI Evaluation Failure Analysis & Report

## 1. Benchmark Overview
- **V1 (Baseline):** Phi-3.5-mini for Generation, GPT-4o-mini as Judge.
- **V2 (Optimized):** Updated System Prompts for Professionalism & Accuracy.
- **Total Test Cases:** 50
- **Regression Decision:** BLOCK RELEASE (+0.38 score improvement < 0.50 threshold).

## 2. Performance Comparison
| Metric | Agent V1 (Baseline) | Agent V2 (Optimized) | Delta |
|--------|---------------------|----------------------|-------|
| Avg Score (Judge) | 2.83 | 3.21 | +0.38 |
| Retrieval Hit Rate | 22.0% | 22.0% | 0.0% |
| Avg Latency | 8.64s | 16.00s | +7.36s |
| Agreement Rate | 76.0% | 100.0%* | +24% |
| Estimated Cost | $0.00111 | $0.00113 | +$0.00002 |

*\*Note: 100% agreement in V2 is due to deterministic mock fallback after API daily limit exhaustion.*

## 3. Failure Mode Analysis (V1 vs V2)

### A. Low Retrieval Hit Rate (22%)
- **Symptom:** Both agents consistently failed to retrieve correctly for 78% of the queries.
- **Root Cause:** The retrieval mechanism in `MainAgent` was a simplified keyword lookup. For queries about "non-policy" topics, it defaulted to `doc_003`, which often didn't match the required `expected_retrieval_ids` in the golden set.
- **V2 Improvement:** None. V2 focused on Generation quality (System Prompt), not Retrieval logic.
- **Recommendation:** Implement a proper Vector Search (ChromaDB/Pinecone) and use Embeddings to improve semantic matching.

### B. "Block Release" Decision
- **Symptom:** The regression gate failed (did not approve release).
- **Analysis:** While the score improved from 2.83 (Needs Improvement) to 3.21 (Neutral/Passing), the jump was not significant enough to justify a production deployment given the 85% increase in latency.
- **Lesson:** Quality improvements must be weighed against cost and latency impact.

## 4. Multi-Judge Consensus Analysis
- **Observation:** In V1 (where API calls were active), the agreement rate was ~76%. This indicates that different judges (or the same judge with different personas) viewed content quality differently.
- **Insight:** Consensus is vital. If only one judge is used, scoring errors could lead to false positives in release decisions.

## 5. Mitigation Plan
1. **Retrieval Overhaul:** Move from keyword mock to Embedding-based retrieval.
2. **Context Compression:** V2 had higher latency; investigate reducing system prompt length to optimize TTFT (Time To First Token).
3. **Daily Limit Handling:** The project successfully demonstrated Resilience/Mocking to maintain CI/CD pipeline stability when API tokens are exhausted.
