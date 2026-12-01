"""Retrieval-only evaluation. Does not call the chat model.

Usage:
    python evals/run_eval.py
    python evals/run_eval.py --top-k 4

Requires the embedding dependencies from requirements.txt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from rag.config import Settings  # noqa: E402
from rag.knowledge import load_entries  # noqa: E402
from rag.retrieval import HybridIndex  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--questions", default=str(ROOT / "evals" / "questions.yaml"))
    args = parser.parse_args()

    settings = Settings.from_sources()
    entries = load_entries(settings.knowledge_dir)
    if not entries:
        print("知识库为空，请检查 knowledge/ 目录。")
        return 2

    print(f"知识库条目：{len(entries)}  |  embedding={settings.embedding_backend}:{settings.embedding_model}")
    try:
        index = HybridIndex.build(entries, settings)
    except Exception as error:  # noqa: BLE001
        print(f"构建索引失败：{error}")
        print("请先安装依赖：pip install -r requirements.txt")
        return 2

    questions = yaml.safe_load(Path(args.questions).read_text(encoding="utf-8")) or []
    top_k = args.top_k or settings.top_k
    passed = 0

    total = 0
    for item in questions:
        question = str(item["question"])
        expected = set(item.get("expected") or [])
        results = index.search(question, top_k)
        hit_ids = [result.entry.id for result in results]

        if not expected:
            # 拒答是“生成层”行为（检索仍可能返回弱相关内容），这里只做人工提示，
            # 不计入检索命中率。
            print(f"[MANUAL] {question}")
            print(f"       检索返回：{hit_ids or '（无）'}")
            print("       请到应用里确认模型是否按提示词拒答。")
            continue

        total += 1
        ok = bool(expected.intersection(hit_ids))
        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {question}")
        print(f"       期望：{sorted(expected)}")
        print(f"       命中：{hit_ids or '（无）'}")

    rate = passed / total if total else 0.0
    print(f"\n检索命中率：{passed}/{total} = {rate:.0%}")
    return 0 if rate >= 0.8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
