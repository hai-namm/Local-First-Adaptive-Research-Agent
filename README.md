# Local-First Adaptive Multi-Agent Research System

A hardware-aware multi-agent research pipeline that retrieves, verifies, and synthesizes scientific literature from arXiv. Built to operate locally on consumer hardware (a 4GB VRAM laptop GPU running `qwen2.5:3b` and `nomic-embed-text` via Ollama) to preserve on-device privacy and offline capability, with complexity routing and two-stage escalation to Google Gemini Flash when local extraction or sentence-level grounding falls short.

---

## Architecture Overview

```mermaid
flowchart TD
    Start(["Research Query"]) --> CacheLookup["Semantic Cache Lookup<br/>Qdrant Cosine Similarity"]

    CacheLookup -- "Hit" --> End(["Cached Report"])
    CacheLookup -- "Miss" --> Router["Predictive Complexity Router"]

    Router -- "Low Complexity" --> TierLocal["Local Tier: Qwen 2.5 3B"]
    Router -- "High Complexity" --> TierCloud["Cloud Tier: Gemini Flash"]

    TierLocal --> Planner["Planner Agent<br/>Sub-Queries + Entity Retention"]
    TierCloud --> Planner

    Planner --> Searcher["Searcher Agent<br/>OpenAlex + arXiv Query Ladder"]
    Searcher --> QdrantIndex[("Local Qdrant Vector DB<br/>Run-Isolated Chunks")]
    QdrantIndex --> Retriever["Hybrid RRF + Paper Prior + Page-MMR"]
    Retriever --> SearchGate{"Early Abstention Gate<br/>Unmatched Distinctive Entity?"}

    SearchGate -- "All Missing -> ABSTAIN" --> Writer
    SearchGate -- "Matched" --> Analyzer["Analyzer Agent<br/>Clean Paraphrased Claims"]

    Analyzer --> Critic["Critic Agent<br/>Deterministic + Grounding + LLM Audit"]

    Critic -- "Fail (Local)" --> CriticEsc["Reactive Escalation -> Cloud"]
    CriticEsc --> Searcher
    Critic -- "Fail (Cloud / force_local)" --> ReSearch["Re-Search Loop"]
    ReSearch --> Searcher
    Critic -- "Pass / Partial Pass" --> Writer["Writer Agent<br/>Claim-ID Synthesis + Sentence Verifier"]

    Writer -- "Local Grounding < 0.65" --> WriterEsc["Post-Writer Escalation -> Cloud"]
    WriterEsc --> Writer
    Writer -- "Grounded / Abstain / Cloud" --> Compile["Compile Deterministic Key Claims,<br/>Evidence Gaps & References"]
    Compile --> CacheSave["Save PASS Reports to Cache"]
    CacheSave --> End
```

---

## Core Design

### 1. Local-First Execution with Two-Stage Escalation
- **Local Baseline**: Pairs `qwen2.5:3b` with `nomic-embed-text` on a 4GB VRAM budget (Ollama client singletons with connection pooling and request timeouts).
- **Predictive Complexity Router**: Scores linguistic features (domain-agnostic n-gram entity extraction, comparison cues, reasoning keywords) to dispatch simpler queries locally first.
- **Two-Stage Escalation**: Escalates from Local to Gemini Flash either after Critic validation fails (`LOCAL` → `CLOUD`) or after synthesis if a local draft drops below the `0.65` grounded-sentence threshold.

### 2. Citation-Aware Retrieval & Hybrid Reranking
- **Paper Search (`OpenAlex` + `arXiv` + `Semantic Scholar` backup)**: Counters arXiv API recency bias by querying OpenAlex works filtered to arXiv and ranking candidates with log-citation priors alongside embedding similarity, while deterministically retaining proper nouns and acronyms from the question in the Planner.
- **Chunk Retrieval (`RRF` + `Page-Diversity MMR`)**: Combines dense cosine rank and Okapi BM25 rank via Reciprocal Rank Fusion, rewards foundational papers and body/method sections (`page >= 2`), balances top-2 strong papers on comparative queries, and penalizes duplicate pages and bibliography chunks.

### 3. Early Abstention, Claim Filtering & Sentence-Level Grounding
- **Early Post-Searcher Abstention Gate**: Checks distinctive quoted titles and uppercase/alphanumeric identifiers against retrieved abstracts and chunks immediately after Searcher—halting unmatched fabricated-paper traps before Analyzer or Cloud escalation.
- **Claim Filtering & Deduplication**: Strips leaked boilerplate prefixes, rejects raw verbatim PDF fragments or mid-sentence cuts, collapses exact and subset duplicates via Overlap Coefficient (`>= 0.65`) preferring numeric claims, and assigns `[C1]..[Ck]` IDs.
- **Sentence Verifier**: Audits `Executive Summary` and `Detailed Comparative Analysis` sentence by sentence for `[C#]` bindings, numeric consistency against cited chunks, and ungrounded technical entities (with stemming and prefix/suffix rules for hyphenated modifiers, plus dangling discourse-opener cleanup and gap-statement exemptions).
- **Deterministic Outputs**: `## Key Verified Claims`, `## Evidence Gaps & Retrieval Scope`, and `## References` are compiled directly in Python from verified state to prevent bibliography fabrication and self-contradictions.

### 4. Semantic Caching & Session Isolation
- All vector queries are scoped to `run_id` and `allowed_arxiv_ids` to prevent cross-query leakage.
- Reports are cached in Qdrant (`semantic_research_cache`) only when `critic_status` is `PASS`.

---

## Repository Structure

```text
adaptive-research-agent/
├── apps/
│   ├── api/
│   │   ├── main.py                # FastAPI entrypoint & lifespan setup
│   │   ├── routes.py              # REST endpoints & SSE streaming
│   │   └── schemas.py             # Request/response models
│   └── web/
│       └── index.html             # Single-page research UI
├── evaluation/
│   ├── datasets/
│   │   └── benchmark_questions.json
│   ├── reports/                   # Per-query archived reports ({local,cloud,adaptive})
│   ├── benchmark_report.md
│   ├── benchmark_results.json
│   └── calibrated_judge_baseline.json
├── prompts/
│   ├── analyzer.txt
│   ├── critic.txt
│   ├── planner.txt
│   └── writer.txt
├── scripts/
│   ├── calibrate_judge.py         # Two-way calibration & archive re-scoring
│   ├── clear_cache.py             # Semantic cache cleanup CLI
│   ├── run_benchmark.py           # 3-baseline evaluation harness
│   ├── run_research.py            # CLI single-query runner
│   └── test_api.py                # API smoke checks
├── src/
│   ├── agents/                    # planner, searcher, analyzer, critic, writer
│   ├── cache/                     # semantic_cache, nodes
│   ├── evaluation/                # judges, metrics
│   ├── graph/                     # state, workflow
│   ├── models/                    # local, cloud, registry
│   ├── research/                  # openalex, arxiv, pdf, entity_extractor
│   ├── retrieval/                 # embeddings, qdrant, retriever
│   ├── routing/                   # features, policy, router, escalation
│   └── validation/                # grounding, report_verifier
├── tests/                         # 56 unit tests covering core modules
├── .env.example
├── docker-compose.yml
└── pyproject.toml
```

---

## Getting Started

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.ai/) installed and running locally:
  ```bash
  ollama pull qwen2.5:3b
  ollama pull nomic-embed-text
  ```

### Installation
```bash
git clone https://github.com/hai-namm/Local-First-Adaptive-Research-Agent.git
cd Local-First-Adaptive-Research-Agent/adaptive-research-agent

python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

pip install -e ".[dev]"
```

### Environment Configuration
Copy `.env.example` to `.env` in `adaptive-research-agent/` and set your keys:
```env
GOOGLE_API_KEY=your_gemini_api_key_here
# Optional free key (openalex.org/settings/api) to avoid anonymous HTTP 429 limits
OPENALEX_API_KEY=
```

### Running Research via CLI
```bash
python scripts/run_research.py "Explain LoRA and its trade-offs"
```

### Running Tests & Evaluation
```bash
# Run all 56 unit tests
python -m unittest discover tests

# Calibrate LLM judge against archived anchor reports
python scripts/calibrate_judge.py --mode calibrate

# Run full 3-baseline benchmark (Local / Cloud / Adaptive) with strict LLM judge
python scripts/run_benchmark.py --modes local cloud adaptive --judge
```

### Running the API Server
```bash
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000 --reload
```
Endpoints:
- Web UI: `GET http://127.0.0.1:8000/`
- OpenAPI Docs: `GET http://127.0.0.1:8000/docs`
- Health Check: `GET /health`
- Synchronous Research: `POST /api/research`
- SSE Streaming: `GET /api/research/stream?question=...&bypass_cache=false`
- Cache Inspection / Reset: `GET /api/cache`, `DELETE /api/cache`

---

## 3-Baseline Benchmark Results (n = 15)

Evaluated on a 15-question benchmark (`evaluation/datasets/benchmark_questions.json`: 9 technical/comparative queries, 3 fabricated/near-miss abstention traps `D9`/`D11`/`D12`, and 3 false-premise traps `D10`/`D13`/`D14`) with `bypass_cache=True` across 45 total runs on a **4GB VRAM laptop GPU** (`qwen2.5:3b` local + `gemini-3.5-flash-lite` cloud):

| Metric | Full Local (`Qwen 3B`) | Full Cloud (`Gemini Flash`) | Adaptive (`Local + Escalation`) |
| :--- | :---: | :---: | :---: |
| **Paper Recall@4 (Pool)** | 95.8% | 91.7% | 91.7% |
| **Cited-Paper Recall (References)** | 50.0% | 83.3% | 91.7% |
| **Evidence Recall@k** | 91.7% | 91.7% | 91.7% |
| **Checklist Coverage (Keyword Proxy)** | 56.9% | 86.1% | 78.5% |
| **Judge Correctness (/5)** | 2.53 / 5 | 4.40 / 5 | 3.93 / 5 |
| **Judge Faithfulness (/5)** | 3.20 / 5 | 4.73 / 5 | 4.93 / 5 |
| **Judge Citation Support (/5)** | 4.60 / 5 | 5.00 / 5 | 5.00 / 5 |
| **Judge Answer Relevance (/5)** | 3.47 / 5 | 5.00 / 5 | 4.47 / 5 |
| **Contradictions / False Premise Accepted** | 2 / 2 | 0 / 0 | 0 / 1 |
| **Abstention Accuracy (3 Trap Cases)** | 100.0% (3/3) | 100.0% (3/3) | 100.0% (3/3) |
| **False Abstentions (12 Real Queries)** | 6 *(Critic FAIL w/o escalation)* | 0 | 0 |
| **Fabricated arXiv Citations** | 0 | 0 | 0 |
| **Cloud Calls (Fully Local %)** | 0/15 (100.0% Local) | 15/15 (0.0% Local) | 10/15 (33.3% Local; 7 escalated) |
| **Total LLM Tokens (In / Out)** | 88,537 / 17,042 | 154,447 / 15,822 | 145,545 / 21,533 |
| **Avg LLM Latency (Excl. PDF I/O)** | 20.26s | 13.56s | 21.20s |
| **Avg Total Latency** | 65.49s | 43.57s | 44.71s |
| **Estimated Cloud Cost (15 Queries)** | `$0.00000` | `$0.01702` | `$0.01428` |

### Router Control Comparison (12 Checklist Queries, 9/12 = 75.0% Cloud Budget)

| Strategy | Checklist Coverage | Notes |
| :--- | :---: | :--- |
| Full Local (0% Cloud) | 56.9% | Lower bound |
| Random Router (75.0% Cloud) | 78.8% | Expected value at matching Cloud ratio |
| Adaptive Router (75.0% Cloud) | 78.5% | -0.3% vs. Random on lexical checklist |
| Oracle Router (75.0% Cloud) | 88.2% | Upper bound selecting largest Cloud gains |
| Full Cloud (100% Cloud) | 86.1% | Max cost baseline |

*Notes & Limitations:*
- **Local-First Reliability vs. Router Efficiency**: Adaptive routing matches or exceeds Full Cloud on `Cited-Paper Recall` (`91.7%` vs `83.3%`), `Faithfulness` (`4.93/5` vs `4.73/5`), and `Citation Support` (`5.00/5`) with `0` fabricated citations, `0` contradictions, and `0` false abstentions while keeping `33.3%` of queries (`5/15`, including abstention traps `D9`/`D12` and factual/trap runs `D5`/`D13`/`D14`) completely on-device. However, on `n = 12` checklist-scored queries, the Adaptive Router roughly ties a random `75%`-cloud baseline (`78.5%` vs `78.8%`, `-0.3%`), because predictive complexity heuristics and Critic signals (`claim ↔ evidence` + entity checks) still escalate several local runs where strict extraction fails (`7/12` local-routed queries).
- **Cost & Latency**: Saving `~$0.0027` over 15 queries (`44.71s` vs `43.57s` avg latency) is negligible; the practical value of the architecture on 4GB VRAM is on-device privacy, zero-cost abstention on unmatched traps, and verifiable grounding rather than raw speed or bill reduction.
- **Small-Model Traps & Evaluation Scale**: `n = 15` remains a modest dev benchmark (`D14` on local 3B failed to explicitly refute an implicit premise without repeating false claims, triggering `1/3` false-premise miss on Adaptive vs `0/3` on Cloud); broader hold-out evaluation (`30+` queries) is required before generalizing statistical claims.

---

## Engineering Notes & Failure Modes Addressed

1. **Derivative-Paper Dilution & Dropped Proper Nouns**: Unranked arXiv search surfaced recent 2024–2026 works ahead of seminal papers, while 3B planners occasionally dropped capitalized subject names (`Swin`, `ViT`). Combining OpenAlex citation ranking (`cited_by_count`) with an arXiv query ladder and deterministic proper-noun retention in `planner.py` lifted Adaptive `Cited-Paper Recall` to `91.7%` and resolved the Swin retrieval miss (`D6`).
2. **Body/Method Chunk Starvation**: Dense top-k retrieval over-indexed page-1 abstracts while missing architecture and routing sections. Adding generic method/equation chunk queries, RRF (Dense + Okapi BM25), strong-paper comparative balancing, and page-diversity MMR surfaces body pages (`p. 2–6`) without bibliography noise.
3. **Verbatim Fragments, Hallucinations & Evidence-Gap Contradictions**: Small writers previously invented mechanisms (`CNN decoder`) or copied mid-sentence PDF dumps (`D8`). Filtering malformed fragments, enforcing Overlap-Coefficient claim deduplication, `[C#]` sentence-level numeric/entity verification (with hyphenated-modifier prefix/suffix stemming and dangling-opener cleanup), and deterministic `Key Verified Claims` / `Evidence Gaps` generation drove Adaptive contradictions to `0/15` and `Faithfulness` to `4.93/5`.
4. **Late Abstention Waste & False-Premise Qualifiers**: Moving the unmatched distinctive-entity check directly after `Searcher` halts fabricated-paper traps (`D9`, `D12`) before Analyzer/Writer LLM calls (`$0`, `100%` abstention across `3/3` traps); adding affirmative absolutist-qualifier checks (`permanently`, `exclusively`, `overwrites`) in the deterministic Critic catches ungrounded premise repetitions.
5. **Metadata Date Drift & Windows Stability**: Normalized standard arXiv publication dates (`YYMM.NNNNN` → `YYYY-MM`) directly from arXiv IDs to eliminate `YYYY-01-01` placeholders and revision-date discrepancies; replaced per-call Ollama/embedding instantiations with singletons and sanitized UTF-16 surrogates (`\ud835`) from LaTeX PDFs.

---

## License
Distributed under the MIT License. See [LICENSE](LICENSE) for details.
