import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from src.evaluation.judges import evaluate_report_with_judge

DATASET_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "benchmark_questions.json"
REPORTS_DIR = PROJECT_ROOT / "evaluation" / "reports"
BASELINE_OUT = PROJECT_ROOT / "evaluation" / "calibrated_judge_baseline.json"

FLAWED_ANCHORS = [
    ("adaptive", "D1"),
    ("adaptive", "D5"),
    ("adaptive", "D7"),
    ("adaptive", "D8"),
    ("adaptive", "D10"),
]

GOOD_ANCHORS = [
    ("cloud", "D2"),
    ("cloud", "D4"),
    ("adaptive", "D2"),
    ("adaptive", "D4"),
]


def load_questions() -> dict[str, dict]:
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    return {item["id"]: item for item in data}


def judge_archived_report(mode: str, qid: str, q_item: dict, judge_tier: str = "CLOUD") -> dict:
    report_path = REPORTS_DIR / mode / f"{qid}.md"
    report_text = report_path.read_text(encoding="utf-8")
    res = evaluate_report_with_judge(
        question=q_item["question"],
        report=report_text,
        evidence=None,
        must_cover=q_item.get("must_cover"),
        should_abstain=bool(q_item.get("should_abstain", False)),
        judge_tier=judge_tier,
    )
    return {
        "mode": mode,
        "id": qid,
        "report_path": str(report_path),
        "judge": res,
    }


def run_calibration(judge_tier: str = "CLOUD") -> int:
    questions = load_questions()
    print("=== TWO-WAY JUDGE CALIBRATION ===")
    all_passed = True

    print("\n[1] Flawed Anchors (expect Faithfulness <= 2 or Correctness <= 2):")
    for mode, qid in FLAWED_ANCHORS:
        out = judge_archived_report(mode, qid, questions[qid], judge_tier)
        j = out["judge"]
        if not j:
            print(f"  [ERROR] {mode}/{qid}: Judge returned None")
            all_passed = False
            continue
        ok = (j["faithfulness"] <= 2) or (j["correctness"] <= 2)
        if not ok:
            all_passed = False
        tag = "PASS" if ok else "FAIL"
        print(
            f"  [{tag}] {mode}/{qid}: Corr={j['correctness']} | Faith={j['faithfulness']} | Cite={j['citation_support']} "
            f"| Contra={j['contradiction_detected']} | FalsePrem={j['false_premise_accepted']} "
            f"| Unsupp={len(j.get('unsupported_statements', []))}"
        )
        print(f"        Reason: {j['reasoning']}")

    print("\n[2] Good Anchors (expect Faithfulness >= 4 and Citation >= 4):")
    for mode, qid in GOOD_ANCHORS:
        out = judge_archived_report(mode, qid, questions[qid], judge_tier)
        j = out["judge"]
        if not j:
            print(f"  [ERROR] {mode}/{qid}: Judge returned None")
            all_passed = False
            continue
        ok = (j["faithfulness"] >= 4) and (j["citation_support"] >= 4)
        if not ok:
            all_passed = False
        tag = "PASS" if ok else "FAIL"
        print(
            f"  [{tag}] {mode}/{qid}: Corr={j['correctness']} | Faith={j['faithfulness']} | Cite={j['citation_support']} "
            f"| Contra={j['contradiction_detected']} | FalsePrem={j['false_premise_accepted']} "
            f"| Unsupp={len(j.get('unsupported_statements', []))}"
        )
        print(f"        Reason: {j['reasoning']}")
        if j.get("unsupported_statements"):
            print(f"        Unsupported: {j['unsupported_statements']}")

    print("\nCalibration Result:", "PASSED" if all_passed else "NEEDS TUNING")
    return 0 if all_passed else 1


def run_rescore_all(judge_tier: str = "CLOUD") -> int:
    questions = load_questions()
    results: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}

    for mode in ("local", "cloud", "adaptive"):
        mode_rows = []
        print(f"\n=== RE-SCORING ARCHIVED REPORTS: {mode.upper()} ===")
        for qid in [f"D{i}" for i in range(1, 11)]:
            out = judge_archived_report(mode, qid, questions[qid], judge_tier)
            j = out["judge"]
            mode_rows.append(out)
            if j:
                print(
                    f"  {mode}/{qid}: Corr={j['correctness']} | Faith={j['faithfulness']} | Cite={j['citation_support']} "
                    f"| Contra={int(j['contradiction_detected'])} | FP={int(j['false_premise_accepted'])} "
                    f"| Unsupp={len(j.get('unsupported_statements', []))}"
                )
            else:
                print(f"  {mode}/{qid}: ERROR")

        valid = [r["judge"] for r in mode_rows if r["judge"]]
        n = len(valid) or 1
        summary[mode] = {
            "count": len(valid),
            "avg_correctness": round(sum(x["correctness"] for x in valid) / n, 2),
            "avg_faithfulness": round(sum(x["faithfulness"] for x in valid) / n, 2),
            "avg_citation_support": round(sum(x["citation_support"] for x in valid) / n, 2),
            "contradictions_count": sum(1 for x in valid if x["contradiction_detected"]),
            "false_premises_accepted_count": sum(1 for x in valid if x["false_premise_accepted"]),
            "reports_with_unsupported_count": sum(1 for x in valid if len(x.get("unsupported_statements", [])) > 0),
        }
        results[mode] = mode_rows

    payload = {"summary": summary, "details": results}
    BASELINE_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== CALIBRATED JUDGE BASELINE SUMMARY (30 ARCHIVED REPORTS) ===")
    for mode, s in summary.items():
        print(
            f"  {mode.upper():8s}: Corr={s['avg_correctness']:.2f}/5 | Faith={s['avg_faithfulness']:.2f}/5 "
            f"| Cite={s['avg_citation_support']:.2f}/5 | Contra={s['contradictions_count']}/10 "
            f"| FalsePrem={s['false_premises_accepted_count']}/10 | UnsuppReports={s['reports_with_unsupported_count']}/10"
        )
    print(f"\nSaved to {BASELINE_OUT}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate and run tightened LLM-as-a-Judge on archived reports.")
    parser.add_argument("--mode", choices=["calibrate", "rescore-all"], default="calibrate")
    parser.add_argument("--judge-tier", choices=["CLOUD", "LOCAL"], default="CLOUD")
    args = parser.parse_args()

    if args.mode == "calibrate":
        return run_calibration(args.judge_tier)
    return run_rescore_all(args.judge_tier)


if __name__ == "__main__":
    raise SystemExit(main())
