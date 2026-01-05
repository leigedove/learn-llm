import json
from openai import OpenAI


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


def generate_response(client, prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.7):
    """
    Generate a response using OpenAI Chat Completions API.

    Args:
        client (OpenAI): OpenAI client
        prompt (str): input prompt
        model (str): model name (e.g., gpt-4o, gpt-4o-mini, etc.)
        temperature (float): randomness level

    Returns:
        str: generated response text
    """
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content


def main(prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.7):
    # Load config and API key
    config = load_config()
    api_key = config.get("openai_api_key", "")

    if not api_key:
        raise ValueError("openai_api_key is empty. Please set it in config.json")

    # Create client
    client = OpenAI(api_key=api_key)

    # Generate response
    print("\n--- Prompt ---")
    print(prompt)
    print("\n--- Response ---")
    out = generate_response(client, prompt, model=model, temperature=temperature)
    print(out)


if __name__ == "__main__":

    prompt = (
        "You are given a short paragraph. Extract exactly three key facts as bullet points.\n"
        'Paragraph: "The Eiffel Tower was completed in 1889 for the World\'s Fair in Paris. '
        'It is 330 meters tall and was designed by Gustave Eiffel."\n'
    )

    # Choose a GPT model
    model = "gpt-4o-mini"

    # Generation parameters
    temperature = 0.7

    main(prompt=prompt, model=model, temperature=temperature)
