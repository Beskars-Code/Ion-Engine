import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory


MANIFEST = Path(__file__).resolve().parents[2] / "docs" / "quality-compression.json"
MATH_INSTRUCTION = "\n\nReturn only the final answer as one integer, without units or explanation."


def tasks(quality_dir, human):
    manifest = json.loads(MANIFEST.read_text(encoding="utf8"))
    frozen = (quality_dir / "panel.json").read_bytes()
    if sha256(frozen).hexdigest() != manifest["frozen_panel_sha256"]:
        raise ValueError("Frozen panel digest changed")
    panel = json.loads(frozen)
    source = (quality_dir / "gsm-test.jsonl").read_bytes()
    if sha256(source).hexdigest() != panel["sha256"]:
        raise ValueError("GSM8K test set digest changed")
    gsm = [json.loads(line) for line in source.splitlines()]
    holdout = []
    for i in manifest["gsm8k_holdout_rows_zero_based"]:
        question = gsm[i]
        answer = question["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        holdout.append({
            "id": f"gsm-hold-{i}",
            "kind": "math",
            "prompt": question["question"] + MATH_INSTRUCTION,
            "expected": int(answer),
        })
    return {
        "humaneval": [(task["task_id"], task) for task in human["panel"](True, True)],
        "gsm8k": [(task["id"], task) for task in holdout],
        "panel": [(task["id"], task) for task in panel["items"]],
    }


def generate(args, suites, human, panel):
    base = f"http://127.0.0.1:{args.port}"
    model = panel["get"](base, "/v1/models")["data"][0]["id"]
    sampling = {"temperature": 0, "top_k": 40, "top_p": 0.95, "seed": 42, "max_tokens": 1536}
    rows = read_rows(args.responses)
    selected = [(suite, task_id, task) for suite in suites for task_id, task in suites[suite]]
    keys = [(suite, task_id) for suite, task_id, _ in selected]
    if list(rows) != keys[:len(rows)] or any(row["model"] != model for row in rows.values()):
        raise ValueError("Output does not match this model and frozen task order")
    with args.responses.open("a", encoding="utf8") as out:
        for suite, task_id, task in selected[len(rows):]:
            if suite == "humaneval":
                response = human["stream_one"](f"{base}/v1", model, task, True)
            else:
                response = panel["generate"](base, model, task["prompt"], sampling)
            row = dict(response, suite=suite, id=task_id, model=model)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(suite, task_id, flush=True)


def read_rows(path):
    if not path.exists():
        return {}
    rows = {}
    with path.open(encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            key = (row["suite"], row["id"])
            if key in rows:
                raise ValueError(f"Duplicate response for {key}")
            rows[key] = row
    return rows


def grade_python(task, content, human_dir, human):
    body = human["extract"](content)
    if not body.strip():
        return {"passed": False, "detail": "empty Python submission"}
    job = {key: task[key] for key in ("prompt", "entry_point", "test")}
    job.update(body=body, body_only=True, full_panel=True)
    command = [sys.executable, "-I", str(human_dir / "run.py"), "--grade-worker"]
    return sandboxed_grade(command, job, 12)


def grade_panel(task, content, quality_dir, panel):
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    elif "<think>" in content:
        content = ""
    if task["kind"] == "math":
        extracted = panel["number"](content)
        return {"passed": extracted == task["expected"], "expected": task["expected"], "extracted": extracted}
    block = re.search(r"```(?:javascript|js|ecmascript)?\s*\n([\s\S]*?)\n\s*```", content, re.I)
    code = block[1] if block else content.strip()
    job = {"code": code, "function": task["function"], "cases": task["cases"]}
    result = sandboxed_grade(["node", str(quality_dir / "code-grade.cjs")], job, 8)
    if isinstance(result, dict):
        return result
    return {"passed": all(case["pass"] for case in result), "cases": result}


def sandboxed_grade(command, job, timeout):
    with TemporaryDirectory(prefix="ion-grade-") as scratch:
        try:
            output = subprocess.run(
                command, input=json.dumps(job).encode(), capture_output=True,
                cwd=scratch, timeout=timeout, check=True,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "detail": f"{timeout} s host watchdog"}
    return json.loads(output.stdout)


def grade(args, suites, human, panel):
    rows = read_rows(args.responses)
    expected = {(suite, task_id) for suite in suites for task_id, _ in suites[suite]}
    if rows.keys() != expected:
        raise ValueError(f"Expected {len(expected)} responses, found {len(rows)}")
    results = {}
    for suite, tasks in suites.items():
        scores = {}
        for task_id, task in tasks:
            row = rows[suite, task_id]
            if suite == "humaneval":
                score = grade_python(task, row["content"], args.human_dir, human)
            else:
                score = grade_panel(task, row["text"], args.quality_dir, panel)
            scores[task_id] = score
            print(suite, task_id, score["passed"], flush=True)
        results[suite] = {
            "passed": sum(score["passed"] for score in scores.values()),
            "total": len(scores),
            "items": scores,
        }
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description="Run the frozen Ion quality tasks with greedy generation")
    parser.add_argument("responses", type=Path)
    parser.add_argument("--quality-dir", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--human-dir", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--suite", choices=["humaneval", "gsm8k", "panel"], action="append")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--port", type=int)
    action.add_argument("--output", type=Path)
    args = parser.parse_args()
    human = runpy.run_path(str(args.human_dir / "run.py"))
    panel = runpy.run_path(str(args.quality_dir / "chat.py"))
    suites = tasks(args.quality_dir, human)
    if args.suite:
        suites = {suite: suites[suite] for suite in args.suite}
    if args.port is not None:
        generate(args, suites, human, panel)
    else:
        grade(args, suites, human, panel)


if __name__ == "__main__":
    main()
