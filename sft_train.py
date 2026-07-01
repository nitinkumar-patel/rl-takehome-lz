"""
Task 4, Step 2: SFT training script.

Fine-tunes Qwen2-0.5B-Instruct on the gold dataset (`sft_gold_data.jsonl`) via standard
next-token-prediction SFT (prompt tokens masked out of the loss), then evaluates on the
exact same GSM8K test split / generation procedure used for GRPO -- by directly reusing
main.py's eval_on_test_set/generate_completions, not reimplementing similar logic, so any
accuracy difference is attributable to the model, not to a difference in eval methodology.

Usage (on the GPU box):
    uv run python sft_train.py --num_examples 500 --output_dir output/sft-500
"""
import os
import json
import random
import argparse
from types import SimpleNamespace

import torch
from datasets import Dataset
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq

import llms
import evaluator
import rl_datasets
import main as grpo_main  # reusing eval_on_test_set/generate_completions, see below

MAX_SEQ_LEN = 1042  # matches GRPO's max_prompt_length(256) + max_completion_length(786)


def build_sft_dataset(gold_path: str, pre_prompt: str, tokenizer, num_examples: int, seed: int) -> Dataset:
    with open(gold_path) as f:
        records = [json.loads(line) for line in f]
    random.Random(seed).shuffle(records)
    records = records[:num_examples]

    examples = []
    skipped = 0
    for r in records:
        prompt_msgs = [
            {"role": "system", "content": pre_prompt},
            {"role": "user", "content": r["question"]},
        ]
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(r["response"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]

        if len(prompt_ids) + len(response_ids) > MAX_SEQ_LEN:
            skipped += 1
            continue

        input_ids = prompt_ids + response_ids
        labels = [-100] * len(prompt_ids) + response_ids  # mask the prompt out of the loss
        examples.append({"input_ids": input_ids, "labels": labels, "attention_mask": [1] * len(input_ids)})

    if skipped:
        print(f"Skipped {skipped}/{len(records)} examples exceeding {MAX_SEQ_LEN} tokens")
    print(f"Built {len(examples)} training examples")
    return Dataset.from_list(examples)


def evaluate(model, tokenizer, test_loader, device, output_dir: str) -> float:
    """Reuses main.py's actual eval loop (same prompt format, same num_chains/temperature
    sampling, same correctness criteria as the GRPO runs) rather than reimplementing it, so
    the comparison is methodologically identical, not just on the same data split.
    generate_completions references a module-level `train_loader` global (a pre-existing
    code smell documented in SPEC/task-2-loss-and-training/task_spec.md) -- set it on the
    main module before calling, matching how main.py's own __main__ block does it."""
    eval_args = SimpleNamespace(
        max_prompt_length=256, max_completion_length=786, num_chains=16, temperature=0.9,
        output_dir=output_dir, verbose=True,
    )
    grpo_main.train_loader = test_loader  # pre_prompt is identical across train/test GSM8KLoader instances
    eval_class = evaluator.GSM8kEvaluator()
    os.makedirs(output_dir, exist_ok=True)
    _, accuracy = grpo_main.eval_on_test_set(model, tokenizer, test_loader, eval_class, device, eval_args, round_num=0)
    return accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description="SFT training on the GPT-4o-generated gold dataset")
    parser.add_argument("--model_name", default="Qwen/Qwen2-0.5B-Instruct")
    parser.add_argument("--gold_data", default="sft_gold_data.jsonl")
    parser.add_argument("--num_examples", type=int, default=500, help="Subset size of the gold dataset to train on")
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7111994, help="Same default as main.py, for consistency")
    parser.add_argument("--output_dir", default="output/sft")
    parser.add_argument("--save_model", action="store_true", help="Save model weights (off by default -- only the eval accuracy number is needed for the data-efficiency comparison)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    model, tokenizer = llms.get_llm_tokenizer(args.model_name, device)

    # Same seed as the GRPO runs -> build_gsm8k_dataloaders() reproduces the identical
    # train/test split, so this evaluates on the exact same held-out questions.
    random.seed(args.seed)
    train_loader, test_loader = rl_datasets.build_gsm8k_dataloaders()

    train_dataset = build_sft_dataset(args.gold_data, train_loader.pre_prompt, tokenizer, args.num_examples, args.seed)

    training_args = TrainingArguments(
        output_dir=os.path.join(args.output_dir, "checkpoints"),
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
    )

    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)
    trainer = Trainer(model=model, args=training_args, train_dataset=train_dataset, data_collator=collator)

    train_result = trainer.train()
    print(f"Final training loss: {train_result.training_loss:.4f}")

    if args.save_model:
        model.save_pretrained(os.path.join(args.output_dir, "model"))
        tokenizer.save_pretrained(os.path.join(args.output_dir, "model"))

    model.config.use_cache = True  # re-enable for faster generation during eval
    accuracy = evaluate(model, tokenizer, test_loader, device, args.output_dir)
    print(f"Eval accuracy ({args.num_examples} training examples): {accuracy:.2f}%")

    with open(os.path.join(args.output_dir, "result.json"), "w") as f:
        json.dump({"num_examples": args.num_examples, "accuracy": accuracy, "training_loss": train_result.training_loss}, f, indent=4)


if __name__ == "__main__":
    main()
