# learn-llm

A learning project for experimenting with Large Language Models (LLMs) using OpenAI's GPT models and Meta's Llama 3.

## Overview

This repository contains two scripts for text generation:
- **GPT API Generation**: Using OpenAI's Chat Completions API
- **Llama 3 Generation**: Using HuggingFace Transformers with local models

## Setup

### 1. Environment Setup

Install `uv` (if you haven't already):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

This project uses `uv` for environment management. Install dependencies and sync the environment:
```bash
uv sync
```

Activate the virtual environment:
```bash
source .venv/bin/activate
```

### 2. Get API Keys

**OpenAI API Key** (for `gpt_api_generate.py`):
1. Sign up at [platform.openai.com](https://platform.openai.com)
2. Go to [API Keys](https://platform.openai.com/api-keys)
3. Click "Create new secret key"
4. Copy and save the key

**HuggingFace Token** (for `llama3_generate.py`):
1. Create an account at [huggingface.co](https://huggingface.co)
2. Accept the [Llama 3 license](https://huggingface.co/meta-llama/Meta-Llama-3-8B)
3. Go to [Settings > Access Tokens](https://huggingface.co/settings/tokens)
4. Create a new token with READ permissions
5. Copy and save the token

### 3. Configure API Keys

Create a `config.json` file in the root directory with your API keys:

```json
{
  "openai_api_key": "your-openai-api-key-here",
  "hf_token": "your-huggingface-token-here"
}
```

### 4. Hardware Requirements

- GPU is recommended for running Llama 3 models locally (for faster inference)
- CPU-only mode is supported but will be slower

## Scripts

### 1. GPT API Generation (`scripts/gpt_api_generate.py`)

Uses OpenAI's API to generate text completions.

**Features:**
- Supports GPT-4o, GPT-4o-mini, and other OpenAI models
- Configurable temperature for controlling randomness
- Simple chat completions interface

**Usage:**
```bash
python scripts/gpt_api_generate.py
```

**Parameters:**
- `model`: Model name (default: "gpt-4o-mini")
- `temperature`: Randomness level 0-1 (default: 0.7)
- `prompt`: Input prompt for generation

### 2. Llama 3 Generation (`scripts/llama3_generate.py`)

Runs Llama 3 models locally using HuggingFace Transformers.

**Features:**
- Supports both base and instruct-tuned Llama 3 models
- Automatic GPU detection and usage
- Configurable sampling parameters (temperature, top-k, top-p)
- Compares base vs instruct model outputs

**Usage:**
```bash
python scripts/llama3_generate.py
```

**Parameters:**
- `model_name`: HuggingFace model ID
  - Base: "meta-llama/Meta-Llama-3-8B"
  - Instruct: "meta-llama/Meta-Llama-3-8B-Instruct"
- `max_new_tokens`: Number of tokens to generate (default: 128)
- `temperature`: Sampling temperature (default: 0.7)
- `top_k`: Top-k sampling (default: 40)
- `top_p`: Nucleus sampling (default: 0.9)

## Example Task

Both scripts include an example task that extracts three key facts from a paragraph about the Eiffel Tower, demonstrating structured text extraction capabilities.

