import torch
import pandas as pd
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import os

# Load the dataset with a different encoding
df = pd.read_csv("/Users/urai/Desktop/OneDrive_1_3-31-2025/final_balanced_use_of_force_dataset.csv", encoding='latin1')  # Try latin1 encoding

# Encode labels
label_map = {0: "No interaction", 1: "Compliant communication", 2: "Passive resistance",
             3: "Active resistance", 4: "Assaultive behavior (non-lethal)", 5: "Assaultive behavior (deadly force)"}
df["label"] = df["use_of_force_level"].astype(int)

# Split data into train and test
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df["speech_turn"].tolist(), df["label"].tolist(), test_size=0.2, random_state=42
)

# Load tokenizer
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

class UOF_Dataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = tokenizer(self.texts[idx], padding="max_length", truncation=True, max_length=128, return_tensors="pt")
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

# Create datasets
train_dataset = UOF_Dataset(train_texts, train_labels)
test_dataset = UOF_Dataset(test_texts, test_labels)

# Load pre-trained model
model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=6)

# Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    logging_dir="./logs",
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)

# Train the model
trainer.train()

# Save the model
model.save_pretrained("./uof_model")
tokenizer.save_pretrained("./uof_model")

print("Training complete. Model saved to ./uof_model")