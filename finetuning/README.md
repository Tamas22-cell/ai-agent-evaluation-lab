# Local LoRA / QLoRA practice

This is an optional training experiment. It does not change the hosted evaluation dashboard and does not upload model weights.

## 1. Create a separate environment

From the repository root in PowerShell:

```powershell
python -m venv .venv-finetune
.\.venv-finetune\Scripts\Activate.ps1
python -m pip install -r requirements-finetuning.txt
```

For QLoRA, install a PyTorch build compatible with the local NVIDIA driver and CUDA setup. The training script checks for CUDA and fails clearly if it is unavailable. Use LoRA without 4-bit quantization otherwise.

## 2. Run a tiny LoRA exercise

```powershell
python finetuning/train_lora.py --method lora --train-file finetuning/data/sample_train.jsonl --eval-file finetuning/data/sample_eval.jsonl --output-dir outputs/qwen-lora
```

For 4-bit QLoRA, change `--method lora` to `--method qlora`.

The default base model is `Qwen/Qwen2.5-0.5B-Instruct`. Override it with `--model` to use another compatible causal language model.

## 3. Inspect the result

The output directory contains the PEFT adapter, tokenizer files, trainer checkpoints, and `eval_metrics.json`. The base model is not copied into the adapter output. Compare the base model and adapter on the same held-out evaluation prompts before claiming an improvement.

The included JSONL files are tiny pipeline examples only. They are not a useful training corpus and their evaluation loss does not prove that the model learned the task. Replace them with a larger, reviewed dataset and keep a separate held-out evaluation set.

## Dataset format

Each JSONL line contains a chat conversation:

```json
{"messages":[{"role":"user","content":"Question"},{"role":"assistant","content":"Grounded answer"}]}
```

## Notes

- Only user and assistant messages are accepted by the starter validator.
- The script uses rank-8 LoRA adapters, one-example batches, gradient accumulation, and one epoch by default.
- QLoRA uses 4-bit NF4 with double quantization when CUDA is available.
- The cross-platform requirements are isolated in `requirements-finetuning.txt`; do not install them into the web application's environment.
- No Hugging Face token is needed for a public model; gated/private models require the access accepted by their publisher.

For current usage, see the [official TRL PEFT guide](https://huggingface.co/docs/trl/peft_integration) and [SFTTrainer guide](https://huggingface.co/docs/trl/sft_trainer).
