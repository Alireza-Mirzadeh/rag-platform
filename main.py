import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag_platform.config import Settings


def main() -> None:
    settings = Settings.from_environment()

    # "auto" follows the notebook: use CUDA when available, otherwise CPU.
    if settings.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif settings.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("RAG_DEVICE is set to 'cuda', but CUDA is unavailable")
    else:
        device = settings.device

    print(f"Loading {settings.generation_model_name} on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(
        settings.generation_model_name,
        cache_dir=settings.model_cache_dir,
    )
    model = AutoModelForCausalLM.from_pretrained(
        settings.generation_model_name,
        cache_dir=settings.model_cache_dir,
        torch_dtype="auto",
        device_map="auto" if device == "cuda" else None,
    )
    model.eval()

    messages = [{"role": "user", "content": "Say 'setup complete!'"}]
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    input_length = inputs["input_ids"].shape[1]
    inputs = inputs.to(model.get_input_embeddings().weight.device)

    with torch.inference_mode():
        output_tokens = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        output_tokens[0][input_length:],
        skip_special_tokens=True,
    ).strip()
    print(f"Local model response: {response}")
    print("Setup complete!")


if __name__ == "__main__":
    main()
