import torch
from transformers import AutoTokenizer

from model import Mistral


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_NAME = "mistralai/Mistral-7B-v0.1"


# =========================================================
# TOKENIZER
# =========================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

tokenizer.pad_token = tokenizer.eos_token


# =========================================================
# MODEL
# =========================================================
model = Mistral(
    vocab_size=tokenizer.vocab_size,
    dim=512,
    num_layers=8,
    num_heads=8,
    hidden_dim=1536,
    max_seq_len=2048,
)

model.load_state_dict(
    torch.load(
        "checkpoints/minimistral_final.pt",
        map_location=DEVICE,
    )
)

model = model.to(DEVICE)

model.eval()


# =========================================================
# PROMPT
# =========================================================
prompt = "Artificial intelligence is"

input_ids = tokenizer.encode(
    prompt,
    return_tensors="pt",
).to(DEVICE)


# =========================================================
# GENERATE
# =========================================================
output = model.generate(
    input_ids=input_ids,
    max_new_tokens=100,
    temperature=0.8,
    top_k=50,
    eos_token_id=tokenizer.eos_token_id,
)

text = tokenizer.decode(
    output[0],
    skip_special_tokens=True,
)

print(text)