from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

def load_model():
    print(f"Loading model: {MODEL_ID}")
    
    quantization_config = BitsAndBytesConfig(load_in_4bit = True) # so that it can be run on my 4GB of VRAM
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config = quantization_config,
        device_map = "auto",
        dtype = torch.float16,
    )
    
    return tokenizer, model


def generate(tokenizer, model, question: str, context: str, max_new_tokens = 256): 
    messages = [
        {"role": "system", "content": "You are a research assistant specialising in LLM security. Answer using only the provided context. Be precise and technical."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize = False,
        add_generation_prompt = True
    )
    
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens = max_new_tokens,
            do_sample = False,
            pad_token_id = tokenizer.eos_token_id,
        )
    
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()