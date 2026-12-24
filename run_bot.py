import argparse
import csv
import os
import time
from pathlib import Path
from dotenv import load_dotenv

from src.loader import load_articles
from src.retriever import build_index
from src.bot import answer_question, create_groq_client


def load_questions(csv_path: str | Path) -> list[dict]:
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run Hearth Fibre Help Centre Answer Bot")
    parser.add_argument("--articles", default="articles", help="Path to articles directory")
    parser.add_argument("--questions", default="questions.csv", help="Path to questions.csv")
    parser.add_argument("--output", default="answers.csv", help="Output CSV path")
    parser.add_argument("--ids", default="", help="Optional comma-separated IDs for quick smoke test, e.g. Q01,Q04,Q18")
    parser.add_argument("--delay", type=float, default=1.2, help="Seconds to pause between calls to avoid rate limits")
    args = parser.parse_args()

    articles = load_articles(args.articles)
    index = build_index(articles)
    questions = load_questions(args.questions)

    if args.ids:
        wanted = {qid.strip().upper() for qid in args.ids.split(",") if qid.strip()}
        questions = [q for q in questions if q["id"].strip().upper() in wanted]

    client = create_groq_client()
    primary_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    fallback_model = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")

    rows = []
    answered_count = 0
    unanswered_ids = []

    print(f"Loaded {len(articles)} articles. Processing {len(questions)} questions...\n")

    for i, item in enumerate(questions, start=1):
        qid = item["id"].strip()
        question_text = item["question"].strip()

        result = answer_question(
            question=question_text,
            index=index,
            client=client,
            primary_model=primary_model,
            fallback_model=fallback_model,
        )

        if result.answered:
            answered_count += 1
        else:
            unanswered_ids.append(qid)

        article_str = ";".join(result.article_ids)
        rows.append({"id": qid, "answer": result.answer, "article_ids": article_str})
        status = "ANSWERED" if result.answered else "UNANSWERED"
        print(f"[{i:02d}/{len(questions):02d}] {qid} | {status:10s} | cites={article_str or '-':10s} | {result.answer[:85]}")

        if i < len(questions) and args.delay > 0:
            time.sleep(args.delay)

    # Write exact required CSV format: id,answer,article_ids
    with open(args.output, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "answer", "article_ids"])
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Final Bot Summary ===")
    print(f"Total questions  : {len(questions)}")
    print(f"Answered         : {answered_count}")
    print(f"Could not answer : {len(unanswered_ids)}")
    if unanswered_ids:
        print(f"Unanswered IDs   : {', '.join(unanswered_ids)}")
    print(f"Output saved to  : {args.output}")


if __name__ == "__main__":
    main()