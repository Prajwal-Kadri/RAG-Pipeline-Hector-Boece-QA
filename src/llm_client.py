"""All LLM calls go here, so the rest of the pipeline is provider-agnostic."""

from __future__ import annotations

from functools import cache
import os
from pathlib import Path
from openai import OpenAI


def _load_env_fallback(var_name: str) -> str | None:
    """Look up `var_name` in os.environ, then in local/parent .env files."""
    if os.environ.get(var_name):
        return os.environ[var_name]
    for base in (Path.cwd(), *Path.cwd().parents, Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
        env_file = base / ".env"
        if env_file.is_file():
            for raw_line in env_file.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if line.startswith(f"{var_name}="):
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        os.environ[var_name] = val
                        return val
    return None


@cache
def get_model_and_tokenizer(model_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", torch_dtype=torch.float16)
    return model, tokenizer


@cache
def get_gateway_client():
    api_key = _load_env_fallback("CMU_AI_GATEWAY_API_KEY")
    if not api_key:
        raise KeyError("CMU_AI_GATEWAY_API_KEY not found in environment or .env")
    return OpenAI(
        api_key=api_key,
        base_url="https://ai-gateway.andrew.cmu.edu",
        max_retries=1,
        timeout=20.0,
    )


def call_llm(prompt: str, **kwargs) -> str:
    """Return the LLM's text response. kwargs includes model_name, temperature
    and seed from config["generation"]; don't hard-code the model."""
    model_name = kwargs.pop("model_name")
    temperature = kwargs.pop("temperature")
    _ = kwargs.get("seed", 0)
    message = [{"role": "user", "content": prompt}]
    response = get_gateway_client().chat.completions.create(
        model=model_name,
        messages=message,
        temperature=temperature,
        max_completion_tokens=1024,
    )
    text = response.choices[0].message.content
    if not isinstance(text, str) or not text.strip():
        raise ValueError("LLM returned empty response")
    return text


def score_sequence_likelihood(
    prompt: str, completion: str, length_normalize: bool = True, model_name: str | None = None, **kwargs
) -> float:
    """Log-probability of `completion` given `prompt` (higher = more likely):
    mean per token if length_normalize, else the sum.
    """
    import torch

    model, tokenizer = get_model_and_tokenizer(model_name)
    message = [{"role": "user", "content": prompt}]
    prompt_id = tokenizer.apply_chat_template(
        message, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(model.device)
    completion_id = tokenizer(completion, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    input_id = torch.cat([prompt_id["input_ids"], completion_id], dim=1).to(model.device)
    inputs = {"input_ids": input_id}
    with torch.inference_mode():
        outputs = model(**inputs)
        logits = outputs.logits
        log_probs = torch.log_softmax(logits, dim=-1)
        score = log_probs[:, :-1, :].gather(-1, inputs["input_ids"][:, 1:].unsqueeze(-1)).squeeze(-1)
        score = (
            score[:, prompt_id["input_ids"].shape[1] - 1 :].sum()
            if not length_normalize
            else score[:, prompt_id["input_ids"].shape[1] - 1 :].mean()
        )
    return score.item()
