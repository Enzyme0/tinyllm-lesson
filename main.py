import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "HuggingFaceTB/SmolLM2-360M-Instruct" 

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto", device_map="auto")

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.pad_token_id

messages = [
    {"role": "system", "content": "You are a helpful tutor for students. Keep responses clean, safe, and age-appropriate."},
    {"role": "user", "content": "Explain photosynthesis in 4 simple bullet points."}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
enc = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(model.device)

out = model.generate(
    input_ids=enc["input_ids"],
    attention_mask=enc["attention_mask"],
    pad_token_id=tokenizer.pad_token_id,
    max_new_tokens=120,
    do_sample=False,          # cleaner, less nonsense
    temperature=0.2
)

new_tokens = out[0][enc["input_ids"].shape[1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
