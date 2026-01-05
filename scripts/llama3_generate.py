import torch
import json
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_config(config_file="config.json"):
    """
    Load configuration from a JSON file.

    Args:
        config_file (str): Path to config.json

    Returns:
        dict: configuration dict
    """
    with open(config_file, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model(model_name: str, hf_token: str):
    """
    Load a HuggingFace causal language model.

    Args:
        model_name (str): HuggingFace model ID
        hf_token (str): HF access token (for gated models like Llama)

    Returns:
        AutoModelForCausalLM: loaded model
    """
    # Optional: clean GPU cache
    if torch.cuda.is_available():
        print("GPU is available.")
        torch.cuda.empty_cache()
        print("Cleared GPU cache.")

    # Use float16 on GPU, float32 on CPU
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map="auto",   # auto place on GPU if available
        token=hf_token,      # new parameter (replaces use_auth_token)
    )
    model.eval()
    return model


def load_tokenizer(model_name: str, hf_token: str):
    """
    Load tokenizer.

    Args:
        model_name (str): HuggingFace model ID
        hf_token (str): HF access token

    Returns:
        AutoTokenizer: tokenizer
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=hf_token,
        use_fast=True,
    )

    # Many Llama tokenizers do not have pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
):
    """
    Generate text with sampling.

    Args:
        model: HF model
        tokenizer: HF tokenizer
        prompt (str): input prompt
        max_new_tokens (int): number of tokens to generate (recommended vs max_length)
        temperature (float): sampling temperature
        top_k (int): top-k sampling
        top_p (float): nucleus sampling

    Returns:
        str: generated response
    """
    inputs = tokenizer(prompt, return_tensors="pt", padding=True).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated part without prompt
    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return response.strip()


def main(
    model_name: str,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
):
    # Load config and token
    config = load_config()
    hf_token = config.get("hf_token", "")

    if not hf_token:
        raise ValueError("hf_token is empty. Please set it in config.json")

    # Load model/tokenizer
    print(f"Loading model: {model_name}")
    model = load_model(model_name, hf_token)
    tokenizer = load_tokenizer(model_name, hf_token)

    # Generate
    print("\n--- Prompt ---")
    print(prompt)
    print("\n--- Response ---")
    response = generate_response(
        model, tokenizer, prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    print(response)


if __name__ == "__main__":
    # Two models: base vs instruct
    base_model = "meta-llama/Meta-Llama-3-8B"
    instruct_model = "meta-llama/Meta-Llama-3-8B-Instruct"

    # Same prompt for both models
    prompt = (
        "You are given a short paragraph. Extract exactly three key facts as bullet points.\n"
        'Paragraph: "The Eiffel Tower was completed in 1889 for the World\'s Fair in Paris. '
        'It is 330 meters tall and was designed by Gustave Eiffel."\n'
    )

    # Generation parameters (keep same for fair comparison)
    max_new_tokens = 128
    temperature = 0.7
    top_k = 40
    top_p = 0.9

    print("\n==============================")
    print("BASE MODEL OUTPUT")
    print("==============================\n")
    main(
        model_name=base_model,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )

    print("\n\n==============================")
    print("INSTRUCT MODEL OUTPUT")
    print("==============================\n")
    main(
        model_name=instruct_model,
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )

