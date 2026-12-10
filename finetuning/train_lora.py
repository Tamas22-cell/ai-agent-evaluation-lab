from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def read_chat_jsonl(path: Path) -> Dataset:
    """Load and validate one JSONL file with conversational SFT records."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            if not raw_line.strip():
                continue
            row = json.loads(raw_line)
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(
                    f"{path}:{line_number}: expected a non-empty 'messages' list"
                )
            for message in messages:
                if (
                    not isinstance(message, dict)
                    or message.get("role") not in {"user", "assistant"}
                    or not isinstance(message.get("content"), str)
                    or not message["content"].strip()
                ):
                    raise ValueError(
                        f"{path}:{line_number}: each message needs a user/assistant "
                        "role and non-empty string content"
                    )
            if messages[-1]["role"] != "assistant":
                raise ValueError(
                    f"{path}:{line_number}: the final message must be from assistant"
                )
            rows.append(row)

    if not rows:
        raise ValueError(f"No training examples found in {path}")
    return Dataset.from_list(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a small local LoRA or QLoRA adapter with TRL SFTTrainer."
    )
    parser.add_argument("--method", choices=("lora", "qlora"), default="lora")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Base model ID or local model directory.",
    )
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--eval-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/qwen-lora"))
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=512)
    return parser.parse_args()


def build_quantization_config(method: str) -> BitsAndBytesConfig | None:
    if method == "lora":
        return None
    if not torch.cuda.is_available():
        raise RuntimeError(
            "QLoRA needs a CUDA GPU supported by bitsandbytes. "
            "Use --method lora for an unquantized adapter run."
        )

    compute_dtype = (
        torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.max_length < 32:
        raise ValueError("--epochs must be positive and --max-length at least 32")

    train_dataset = read_chat_jsonl(args.train_file)
    eval_dataset = read_chat_jsonl(args.eval_file)
    quantization_config = build_quantization_config(args.method)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    use_fp16 = bool(torch.cuda.is_available() and not use_bf16)

    training_config = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        max_length=args.max_length,
        report_to="none",
        seed=42,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=True,
    )

    trainer = SFTTrainer(
        model=args.model,
        args=training_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
        quantization_config=quantization_config,
    )
    trainer.train()
    metrics = trainer.evaluate()
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    serializable_metrics = {
        key: float(value) if isinstance(value, (int, float)) else str(value)
        for key, value in metrics.items()
    }
    (args.output_dir / "eval_metrics.json").write_text(
        json.dumps(serializable_metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Adapter saved to: {args.output_dir}")
    print(f"Evaluation metrics saved to: {args.output_dir / 'eval_metrics.json'}")


if __name__ == "__main__":
    main()
