# AI Agent Evaluation Lab

[![AI Agent Evaluation Lab — portfolio overview](evaluation-lab%20%281%29.webp)](https://ai-engineering-cloud-platform.vercel.app/)

An AI engineering platform for evaluating local
large language models, performance, accuracy,
RAG capabilities, and tool calling.

## Features

- Local LLM inference with Ollama
- NVIDIA GPU acceleration
- Model performance benchmarking
- Automated accuracy evaluation
- RAG evaluation
- Tool calling evaluation
- Interactive Streamlit dashboard
- CSV report export
- Automated pytest unit tests
- GitHub Actions CI configuration

## Technology Stack

- Python 3.14
- Ollama
- Qwen2.5 7B
- Qwen3 8B
- Streamlit
- Pandas
- Pytest
- GitHub Actions

## Hardware Environment

- AMD Ryzen 7 5700X3D
- NVIDIA RTX 3060 12 GB
- 32 GB RAM

## Project Structure

```text
ai-agent-evaluation-lab/
├── .github/workflows/
├── benchmarks/
├── data/
├── reports/
├── src/
├── tests/
├── app.py
├── requirements.txt
└── README.md
```

## Installation

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Install Ollama and download the required models:

```bash
ollama pull qwen2.5:7b
ollama pull qwen3:8b
```

## Run Benchmarks

```bash
python -m benchmarks.model_benchmark
python -m benchmarks.accuracy_benchmark
python -m benchmarks.rag_benchmark
python -m benchmarks.tool_benchmark
```

## Launch Dashboard

```bash
python -m streamlit run app.py
```

Dashboard: http://localhost:8501

## Automated Testing

```bash
python -m pytest -v -p no:cacheprovider
```

## Initial Results

| Model | Accuracy |
|---|---:|
| Qwen2.5 7B | 100% |
| Qwen3 8B | 100% |

Unit tests: 7 passed.

Results represent the initial limited test suite
and do not establish general model reliability.

## Related cloud Evaluation Lab

The companion [AI Engineering Cloud Platform](https://github.com/Tamas22-cell/ai-engineering-cloud-platform) extends the evaluation portfolio with dataset-aware regression benchmarking, LoRA / QLoRA GPU-worker workflows, SHA-256 adapter manifests, held-out report import, model registry, authenticated metric persistence and PostgreSQL readback.

On 2026-12-11, the cloud platform's LoRA workflow was verified through production JSON import, model registration, experiment creation, metric persistence/readback and run completion using Qwen2.5-0.5B-LoRA (PEFT). The imported report recorded exact_match = 0.0 on two samples; this verifies the workflow, not general model quality. External report authenticity and QLoRA GPU execution remain unverified.

- [Live cloud platform — MLOps](https://ai-engineering-cloud-platform.vercel.app/)
- [Adapter evaluation implementation and GPU worker guide](https://github.com/Tamas22-cell/ai-engineering-cloud-platform/tree/main/backend/gpu_worker)
- [PR #87](https://github.com/Tamas22-cell/ai-engineering-cloud-platform/pull/87) and [PR #88](https://github.com/Tamas22-cell/ai-engineering-cloud-platform/pull/88)

These capabilities are implemented in the companion cloud platform, not the standalone Streamlit lab. This section documents the relationship without claiming that the standalone application runs the adapter pipeline.

## Roadmap

- Semantic evaluation
- Hallucination detection
- Advanced RAG benchmarking
- AI security evaluation
- Cloud LLM comparison
- Token cost analysis
- n8n workflow integration
- Automated evaluation pipelines

## Project Status

Active development.
GitHub Actions CI validation pending.

## Author

Tamas Nemeth