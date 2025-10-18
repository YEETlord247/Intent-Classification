import torch
import whisper
import pandas as pd
from pathlib import Path
import logging
import sys
from transformers import WhisperProcessor, WhisperForConditionalGeneration, Seq2SeqTrainingArguments, Seq2SeqTrainer
from datasets import Dataset, Audio
import numpy as np
from typing import List, Dict
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('whisper_fine_tuning.log')
    ]
)
logger = logging.getLogger(__name__)

# Constants
MODEL_NAME = "openai/whisper-base"
TRAINING_DATA_PATH = Path("./police_audio_dataset")
MODEL_SAVE_PATH = Path("./fine_tuned_whisper")
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 1e-5
NUM_TRAIN_EPOCHS = 3

def load_training_data() -> Dataset:
    """Load and prepare the training dataset."""
    try:
        # Load the dataset metadata
        metadata_path = TRAINING_DATA_PATH / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
            
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        

        # Create dataset
        dataset = Dataset.from_dict({
            "audio": [str(TRAINING_DATA_PATH / item["audio_file"]) for item in metadata],
            "text": [item["transcription"] for item in metadata]
        })
        
        # Load audio files
        dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
        
        logger.info(f"Loaded {len(dataset)} training examples")
        return dataset
        
    except Exception as e:
        logger.error(f"Error loading training data: {str(e)}")
        sys.exit(1)

def prepare_dataset(dataset: Dataset, processor: WhisperProcessor) -> Dataset:
    """Prepare the dataset for training."""
    def prepare_example(batch):
        # Load and resample audio
        audio = batch["audio"]
        
        # Compute input features
        input_features = processor(
            audio["array"],
            sampling_rate=audio["sampling_rate"],
            return_tensors="pt"
        ).input_features[0]
        
        # Compute labels
        labels = processor.tokenizer(batch["text"]).input_ids
        
        return {
            "input_features": input_features,
            "labels": labels
        }
    
    return dataset.map(
        prepare_example,
        remove_columns=dataset.column_names,
        num_proc=4
    )

def train_model():
    """Fine-tune the Whisper model on police-specific terminology."""
    try:
        logger.info("Starting Whisper model fine-tuning")
        
        # Load processor and model
        processor = WhisperProcessor.from_pretrained(MODEL_NAME)
        model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
        
        # Load and prepare dataset
        dataset = load_training_data()
        prepared_dataset = prepare_dataset(dataset, processor)
        
        # Split dataset
        train_test_split = prepared_dataset.train_test_split(test_size=0.1)
        train_dataset = train_test_split["train"]
        eval_dataset = train_test_split["test"]
        
        # Define training arguments
        training_args = Seq2SeqTrainingArguments(
            output_dir=str(MODEL_SAVE_PATH),
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            learning_rate=LEARNING_RATE,
            num_train_epochs=NUM_TRAIN_EPOCHS,
            fp16=True,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            logging_steps=100,
            report_to="tensorboard",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            push_to_hub=False
        )
        
        # Create trainer
        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=processor.tokenizer
        )
        
        # Train the model
        logger.info("Starting training...")
        trainer.train()
        
        # Save the model
        logger.info(f"Saving fine-tuned model to {MODEL_SAVE_PATH}")
        trainer.save_model(str(MODEL_SAVE_PATH))
        processor.save_pretrained(str(MODEL_SAVE_PATH))
        
        logger.info("Fine-tuning completed successfully")
        
    except Exception as e:
        logger.error(f"Error during fine-tuning: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    train_model() 