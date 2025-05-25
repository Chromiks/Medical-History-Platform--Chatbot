from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

def load_comet_model(model_name="mismayil/comet-bart-ai2"):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, use_auth_token=True)
    return tokenizer, model

def comet_infer(prompts, tokenizer, model, top_k=1):
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=50,
            num_return_sequences=top_k,
            do_sample=True,
            top_p=0.9,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)