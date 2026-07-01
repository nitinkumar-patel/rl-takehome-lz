"""
Task 4, Step 1: generate a "gold standard" SFT dataset.

GPT-4o solves GSM8K training questions in this repo's exact <reasoning>/<answer>
XML format; only responses with a verified-correct final answer are kept.

Usage:
    export OPENAI_API_KEY=...   # or put it in a local .env file (gitignored)
    uv run --group sft python generate_sft_gold_data.py --num_questions 1200
"""
import os
import json
import time
import random
import argparse
import concurrent.futures as cf

from openai import OpenAI
from tqdm import tqdm

import rl_datasets
import evaluator

SYSTEM_PROMPT = """You are a careful math tutor. Solve the given grade-school math word problem.
You must reply in exactly the following XML format and nothing else:

<reasoning>
...your step-by-step reasoning...
</reasoning>
<answer>
INTEGER
</answer>

Rules:
- The very first characters of your response must be "<reasoning>\\n".
- The very last characters of your response must be "\\n</answer>".
- Do not write anything outside the <reasoning>...</reasoning> and <answer>...</answer> tags.
- The <answer> section must contain a single integer (optionally with a leading minus sign) and no other characters.
- Do not add extra tags, headings, or commentary."""


def load_env_file(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def generate_one(client: OpenAI, model: str, question: str, answer, eval_instance, max_retries: int = 5) -> dict:
    last_error = None
    for attempt in range(max_retries):
        try:
            if attempt > 0:
                time.sleep(min(2 ** attempt, 30) + random.random())
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                temperature=0.2,
            )
            text = resp.choices[0].message.content
            pred = eval_instance._extract_xml_answer(text)
            pred_i = eval_instance._parse_int(pred)
            gt_i = eval_instance._parse_int(str(answer).strip())
            is_correct = pred_i is not None and gt_i is not None and pred_i == gt_i
            return {"question": question, "response": text, "answer": answer, "correct": is_correct}
        except Exception as e:  # noqa: BLE001 - want to retry on any transient API error
            last_error = e
    return {"question": question, "response": None, "answer": answer, "correct": False, "error": str(last_error)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate gold SFT data via GPT-4o")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--num_questions", type=int, default=1200, help="How many train questions to attempt (some will be filtered out)")
    parser.add_argument(
        "--seed", type=int, default=7111994,
        help="Must match main.py's --seed default used for the actual GRPO training runs, "
             "so build_gsm8k_dataloaders() reproduces the identical train/test split here -- "
             "otherwise a 'train' question sampled for SFT could actually be one of the GRPO "
             "eval set's held-out test questions (data leakage).",
    )
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--output", default="sft_gold_data.jsonl")
    args = parser.parse_args()

    load_env_file()
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY not set (export it, or put it in a local .env file).")

    random.seed(args.seed)
    train_loader, test_loader = rl_datasets.build_gsm8k_dataloaders()
    print(f"Train pool: {len(train_loader.questions)} questions | held-out test (untouched): {len(test_loader.questions)} questions")

    n = min(args.num_questions, len(train_loader.questions))
    indices = random.sample(range(len(train_loader.questions)), n)
    sampled = [(train_loader.questions[i], train_loader.answers[i]) for i in indices]

    client = OpenAI()
    eval_instance = evaluator.GSM8kEvaluator()

    results = []
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = [ex.submit(generate_one, client, args.model, q, a, eval_instance) for q, a in sampled]
        for f in tqdm(cf.as_completed(futures), total=len(futures), desc="Generating"):
            results.append(f.result())

    correct = [r for r in results if r["correct"]]
    errored = [r for r in results if r.get("error")]
    wrong = [r for r in results if not r["correct"] and not r.get("error")]
    print(f"Attempted {len(results)}, kept {len(correct)} correct ({len(correct) / len(results) * 100:.1f}%), {len(wrong)} wrong answers, {len(errored)} hit API errors after retries")

    if errored:
        error_log = args.output + ".errors.jsonl"
        with open(error_log, "w") as f:
            for r in errored:
                f.write(json.dumps({"question": r["question"], "error": r["error"]}) + "\n")
        print(f"Logged {len(errored)} errors to {error_log} -- sample:")
        seen = set()
        for r in errored:
            msg = r["error"]
            if msg not in seen:
                seen.add(msg)
                print(f"  - {msg[:200]}")
            if len(seen) >= 5:
                break

    with open(args.output, "w") as f:
        for r in correct:
            f.write(json.dumps({"question": r["question"], "response": r["response"], "answer": r["answer"]}) + "\n")
    print(f"Saved {len(correct)} verified examples to {args.output}")


if __name__ == "__main__":
    main()
