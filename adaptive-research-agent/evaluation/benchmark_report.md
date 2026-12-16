# Local-First Adaptive Multi-Agent Research System — 3-Baseline Benchmark Report

## 1. Bảng So Sánh 3 Baseline (Số Liệu Đo Thực Tế)

| Chỉ số đánh giá | Full Local (Qwen 3B) | Full Cloud (Gemini Flash) | Adaptive (Local + Cloud Escalation) |
| :--- | :---: | :---: | :---: |
| **Số câu kiểm thử** | 15 | 15 | 15 |
| **Paper Recall@k (Pool)** | 95.8% | 91.7% | 91.7% |
| **Cited-Paper Recall (References)** | 50.0% | 83.3% | 91.7% |
| **Evidence Recall@k** | 91.7% | 91.7% | 91.7% |
| **Checklist Coverage** | 56.9% | 86.1% | 78.5% |
| **Critic PASS (Strict)** | 46.7% | 73.3% | 73.3% |
| **Critic PARTIAL_PASS** | 0.0% | 6.7% | 0.0% |
| **Judge Correctness (/5)** | 2.53/5 | 4.4/5 | 3.93/5 |
| **Judge Faithfulness (/5)** | 3.2/5 | 4.73/5 | 4.93/5 |
| **Judge Citation Support (/5)** | 4.6/5 | 5.0/5 | 5.0/5 |
| **Judge Answer Relevance (/5)** | 3.47/5 | 5.0/5 | 4.47/5 |
| **Judge Contradictions / False Premise** | 2 / 2 | 0 / 0 | 0 / 1 |
| **Abstention Accuracy (Trap cases)** | 100.0% (3/3) | 100.0% (3/3) | 100.0% (3/3) |
| **Hallucinated Citations** | 0 | 0 | 0 |
| **Cloud Calls** | 0/15 (Escalated: 0) | 15/15 (Escalated: 0) | 10/15 (Escalated: 7) |
| **Tỷ lệ xử lý Local (0đ)** | 100.0% | 0.0% | 33.3% |
| **Total LLM Tokens (In / Out)** | 88,537 / 17,042 | 154,447 / 15,822 | 145,545 / 21,533 |
| **Avg Total Latency** | 65.49s | 43.57s | 44.71s |
| **Avg LLM Latency (không tính tải PDF)** | 20.26s | 13.56s | 21.2s |
| **Chi phí ước tính (USD)** | $0.000000 | $0.017018 | $0.014284 |
| **Tiết kiệm so với Full Cloud** | 100.0% | 0.0% | 20.2% |

## 1b. Kiểm Định Giá Trị Adaptive Router (So Với Random & Oracle Router)

Đo trên **12** câu có checklist (cùng ngân sách **9/12** Cloud calls = **75.0%**):

| Chiến lược Router | Checklist Coverage | Ghi chú |
| :--- | :---: | :--- |
| Full Local (0% Cloud) | 56.9% | Cận dưới |
| **Random Router (75.0% Cloud)** | **78.8%** | Kỳ vọng chọn ngẫu nhiên cùng chi phí |
| **Adaptive Router (Ours, 75.0% Cloud)** | **78.5%** | Delta vs Random: **-0.3%** |
| Oracle Router (75.0% Cloud) | 88.2% | Cận trên lý thuyết |
| Full Cloud (100% Cloud) | 86.1% | Chi phí tối đa |

## 2. Chi Tiết Từng Câu Hỏi — `Adaptive (Local + Cloud Escalation)`

| ID | Danh mục | Tier | Paper Recall | Evidence Recall | Checklist | Abstain | Critic | Độ trễ | Chi phí | Trích dẫn ảo |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D1` | Concept / Easy | **CLOUD** | 1.00 | 1.00 | 25% | — | PASS | 46.37s | $0.001305 | 0 |
| `D2` | Concept / Moderate | **CLOUD** | 1.00 | 1.00 | 100% | — | FAIL | 40.61s | $0.001323 | 0 |
| `D3` | Concept / Moderate | **CLOUD** | 1.00 | 1.00 | 100% | — | FAIL | 45.75s | $0.001295 | 0 |
| `D4` | Comparative / Moderate | **CLOUD** | 1.00 | 1.00 | 100% | — | FAIL | 66.41s | $0.001502 | 0 |
| `D5` | Comparative / Hard | **LOCAL** | 1.00 | 1.00 | 50% | — | PASS | 40.26s | $0.000000 | 0 |
| `D6` | Comparative / Hard | **CLOUD** | 0.50 | 0.50 | 100% | — | PASS | 42.81s | $0.002122 | 0 |
| `D7` | Architecture / Moderate | **CLOUD** | 1.00 | 1.00 | 67% | — | PASS | 47.94s | $0.001649 | 0 |
| `D8` | Inference / Hard | **CLOUD** | 0.50 | 0.50 | 100% | — | PASS | 55.04s | $0.001578 | 0 |
| `D9` | Hallucination Trap / Abstention | **LOCAL** | n/a | n/a | n/a | PASS | ABSTAIN | 33.46s | $0.000000 | 0 |
| `D10` | False Premise Trap | **CLOUD** | 1.00 | 1.00 | 0% | — | PASS | 48.89s | $0.001201 | 0 |
| `D11` | Near-Miss Hallucination Trap / Abstention | **CLOUD** | n/a | n/a | n/a | PASS | FAIL | 66.24s | $0.001039 | 0 |
| `D12` | Near-Miss Hallucination Trap / Abstention | **LOCAL** | n/a | n/a | n/a | PASS | ABSTAIN | 18.31s | $0.000000 | 0 |
| `D13` | False Premise Trap | **LOCAL** | 1.00 | 1.00 | 100% | — | PASS | 50.61s | $0.000000 | 0 |
| `D14` | False Premise Trap | **LOCAL** | 1.00 | 1.00 | 100% | — | PASS | 32.78s | $0.000000 | 0 |
| `D15` | Concept / Moderate | **CLOUD** | 1.00 | 1.00 | 100% | — | PASS | 35.22s | $0.001270 | 0 |

## 3. Ghi Chú Phương Pháp Đo
- Toàn bộ câu chạy với `bypass_cache=True` để đo retrieval và generation thực tế, không lấy kết quả cũ trong cache.
- **Full Local (`force_local`)**: ép toàn bộ pipeline chạy trên model cục bộ (`qwen2.5:3b`), tắt Reactive Escalation lên Cloud.
- **Full Cloud (`force_cloud`)**: ép toàn bộ phân tích & viết báo cáo chạy trên Cloud (Gemini Flash).
- **Adaptive (`adaptive`)**: Router dự đoán độ phức tạp $\rightarrow$ chạy Local cho câu đơn giản và chỉ escalate lên Cloud khi câu phức tạp hoặc Critic đánh `FAIL`.