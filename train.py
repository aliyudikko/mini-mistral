# train.py

import os
import math
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from datasets import load_dataset
from tqdm import tqdm

from model import Mistral


# =========================================================
# CONFIG
# =========================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 4
SEQ_LEN = 256

EPOCHS = 3

LR = 3e-4
WEIGHT_DECAY = 0.1

GRAD_ACCUM = 4

SAVE_DIR = "checkpoints"

MODEL_NAME = "mistralai/Mistral-7B-v0.1"


# =========================================================
# TOKENIZER
# =========================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

tokenizer.pad_token = tokenizer.eos_token


# =========================================================
# DATASET
# =========================================================
class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, seq_len):
        self.examples = []

        for text in texts:

            tokens = tokenizer.encode(text)

            for i in range(0, len(tokens) - seq_len, seq_len):

                chunk = tokens[i : i + seq_len + 1]

                if len(chunk) < seq_len + 1:
                    continue

                self.examples.append(chunk)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):

        chunk = self.examples[idx]

        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)

        return x, y


# =========================================================
# LOAD DATA
# =========================================================
dataset = load_dataset(
    "wikitext",
    "wikitext-2-raw-v1",
)

texts = dataset["train"]["text"]

texts = [t for t in texts if len(t.strip()) > 0]

train_dataset = TextDataset(
    texts=texts,
    tokenizer=tokenizer,
    seq_len=SEQ_LEN,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True,
)


# =========================================================
# MODEL
# =========================================================
model = Mistral(
    vocab_size=tokenizer.vocab_size,
    dim=512,
    num_layers=8,
    num_heads=8,
    hidden_dim=1536,
    max_seq_len=SEQ_LEN,
    dropout=0.1,
)

model = model.to(DEVICE)


# =========================================================
# OPTIMIZER
# =========================================================
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY,
    betas=(0.9, 0.95),
)

total_steps = (
    len(train_loader)
    * EPOCHS
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=total_steps,
)


# =========================================================
# MIXED PRECISION
# =========================================================
scaler = torch.cuda.amp.GradScaler()


# =========================================================
# TRAIN LOOP
# =========================================================
os.makedirs(SAVE_DIR, exist_ok=True)

global_step = 0

model.train()

for epoch in range(EPOCHS):

    pbar = tqdm(train_loader)

    for step, (x, y) in enumerate(pbar):

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        with torch.cuda.amp.autocast():

            outputs = model(
                input_ids=x,
                targets=y,
            )

            loss = outputs["loss"]

            loss = loss / GRAD_ACCUM

        scaler.scale(loss).backward()

        if (step + 1) % GRAD_ACCUM == 0:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0,
            )

            scaler.step(optimizer)

            scaler.update()

            optimizer.zero_grad(set_to_none=True)

            scheduler.step()

            global_step += 1

        pbar.set_description(
            f"epoch={epoch} loss={loss.item() * GRAD_ACCUM:.4f}"
        )

    # =====================================================
    # SAVE CHECKPOINT
    # =====================================================
    checkpoint_path = os.path.join(
        SAVE_DIR,
        f"minimistral_epoch_{epoch}.pt",
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
        },
        checkpoint_path,
    )

    print(f"saved: {checkpoint_path}")


# =========================================================
# FINAL SAVE
# =========================================================
torch.save(
    model.state_dict(),
    os.path.join(SAVE_DIR, "minimistral_final.pt"),
)

print("training complete")