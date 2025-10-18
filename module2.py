import torch
import queue
import sounddevice as sd
import numpy as np
import time
import os
import whisper
import scipy.io.wavfile as wav
import logging
import sys
import requests
import traceback
import pandas as pd
from pathlib import Path
from typing import Optional, List, Tuple, Dict
from urllib.parse import quote
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from scipy import signal
import openai
from datetime import datetime
from pynput import keyboard
from sklearn.model_selection import train_test_split
from datasets import Dataset

# Configure logging with more detailed format
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('force_detection.log')
    ]
)
logger = logging.getLogger(__name__)

# Constants
SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 0.01
CONFIDENCE_THRESHOLD = 0.70
MIN_AUDIO_LENGTH = 0.5  # Minimum audio length in seconds
TRAINING_DATA_PATH = Path("final_balanced_use_of_force_dataset.csv")
MODEL_SAVE_PATH = Path("./intent_model")

# Initialize Whisper model
try:
    logger.info("Loading Whisper model...")
    fine_tuned_path = Path("./fine_tuned_whisper")
    if fine_tuned_path.exists() and (fine_tuned_path / "config.json").exists():
        logger.info("Loading fine-tuned Whisper model...")
        whisper_model = whisper.load_model(str(fine_tuned_path))
        logger.info("Fine-tuned Whisper model loaded successfully")
    else:
        logger.info("Loading Whisper small model for better accuracy...")
        whisper_model = whisper.load_model("small")
        logger.info("Whisper small model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load Whisper model: {str(e)}")
    logger.error(f"Traceback: {traceback.format_exc()}")
    sys.exit(1)

# Intent Categories (based on training data)
INTENT_CATEGORIES = {
    "OutOfBounds": "General conversation or non-threatening statements",
    "ComplianceCommand": "Basic commands for compliance",
    "VerbalWarning": "Verbal warnings before action",
    "ThreatToUseLessLethalForce": "Threats to use less lethal force",
    "ThreatToUseLethalForce": "Threats to use lethal force"
}

# OpenAI Configuration
OPENAI_API_KEY = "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"
openai.api_key = OPENAI_API_KEY

# Transcript tracking
class TranscriptManager:
    def __init__(self):
        self.transcript = []
        self.incident_start_time = None
        
    def start_new_incident(self):
        """Start tracking a new incident"""
        self.transcript = []
        self.incident_start_time = datetime.now()
        
    def add_entry(self, text: str, intent: Optional[str] = None, severity: Optional[str] = None):
        """Add a new entry to the transcript"""
        timestamp = datetime.now()
        entry = {
            "timestamp": timestamp,
            "text": text,
            "intent": intent,
            "severity": severity
        }
        self.transcript.append(entry)
        
    def get_formatted_transcript(self) -> str:
        """Get the transcript formatted for the AI summary"""
        if not self.transcript:
            return ""
            
        formatted = f"Incident started at {self.incident_start_time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        for entry in self.transcript:
            time_str = entry["timestamp"].strftime("%H:%M:%S")
            intent_info = f" (Intent: {entry['intent']}, Severity: {entry['severity']})" if entry['intent'] is not None else ""
            formatted += f"[{time_str}]: {entry['text']}{intent_info}\n"
        return formatted
        
    def generate_summary(self) -> str:
        """Generate a summary of the incident using OpenAI"""
        if not self.transcript:
            return "No incident data available."
            
        try:
            formatted_transcript = self.get_formatted_transcript()
            
            prompt = f"""You are a police dispatcher receiving real-time updates. Based on the following transcript, provide a single sentence summary of the current situation. The summary MUST be 9 words or less.

Focus on:
1. The most recent action or event that requires immediate attention
2. Only facts explicitly stated in the transcript
3. What is happening right now, not past events
4. High-level information that other officers need to know 

Do not:
1. Include the word "Alert:" or any other prefixes
2. Add assumptions or conclusions
3. Include intent classifications or technical details
4. Use past tense unless specifically stated

Transcript: {formatted_transcript}

Output only the factual summary and nothing else."""
            
            response = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a police dispatcher providing real-time updates. Your summaries must be extremely concise (9 words or less) and focus only on the most recent, high-level event requiring immediate attention. Use only explicitly stated facts, no assumptions. Focus on what is happening right now."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=50,
                temperature=0.1
            )
            
            summary = response.choices[0].message.content.strip()
            summary = summary.replace("Alert:", "").strip()
            return summary
            
        except Exception as e:
            logger.error(f"Error generating summary: {str(e)}")
            return "Error generating summary."

# Initialize transcript manager
transcript_manager = TranscriptManager()


def check_audio_devices():
    """Check and log available audio devices"""                  
    try:
        devices = sd.query_devices()
        logger.info("Available audio devices:")
        for i, device in enumerate(devices):
            logger.info(f"[{i}] {device['name']} (in: {device['max_input_channels']}, out: {device['max_output_channels']})")
        
        default_device = sd.query_devices(kind='input')
        logger.info(f"Default input device: {default_device['name']}")
    except Exception as e:
        logger.error(f"Error checking audio devices: {str(e)}")

def load_training_data() -> pd.DataFrame:
    """Load and preprocess the training data"""
    try:
        logger.info(f"Loading training data from {TRAINING_DATA_PATH}")
        if not TRAINING_DATA_PATH.exists():
            logger.error(f"Training data file not found: {TRAINING_DATA_PATH}")
            sys.exit(1)
        
        # Try utf-8 first, then latin1 if it fails
        try:
            df = pd.read_csv(TRAINING_DATA_PATH, encoding='utf-8')
            logger.info("Loaded CSV with utf-8 encoding")
        except UnicodeDecodeError:
            df = pd.read_csv(TRAINING_DATA_PATH, encoding='latin1')
            logger.info("Loaded CSV with latin1 encoding")
        
        logger.info(f"Loaded {len(df)} training examples")
        
        # Map force levels to intent categories
        force_level_to_intent = {
            1: "OutOfBounds",  # General conversation
            2: "ComplianceCommand",  # Basic compliance commands
            3: "VerbalWarning",  # Verbal warnings
            4: "ThreatToUseLessLethalForce",  # Less lethal force threats
            5: "ThreatToUseLethalForce"  # Lethal force threats
        }
        
        # Create intent labels from force levels
        df['intent_label'] = df['use_of_force_level'].map(force_level_to_intent)
        
        # Remove any rows where mapping failed
        df = df.dropna(subset=['intent_label'])
        
        # Log the distribution of intents
        logger.info("Intent distribution:")
        for intent, count in df['intent_label'].value_counts().items():
            logger.info(f"  {intent}: {count}")
        
        return df
    except Exception as e:
        logger.error(f"Error loading training data: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        sys.exit(1)

def train_intent_model(df: pd.DataFrame) -> Tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    """Train a model for intent classification"""
    try:
        logger.info("Preparing to train intent classification model")
        
        # Split data into train and validation sets
        train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['intent_label'])
        
        # Convert to Hugging Face datasets
        train_dataset = Dataset.from_pandas(train_df)
        val_dataset = Dataset.from_pandas(val_df)
        
        # Get unique intents
        intents = sorted(df['intent_label'].unique())
        num_labels = len(intents)
        
        # Create id2label and label2id mappings
        id2label = {i: label for i, label in enumerate(intents)}
        label2id = {label: i for i, label in enumerate(intents)}
        
        logger.info(f"Training model for {num_labels} intents: {intents}")
        
        # Load tokenizer and model
        model_name = "distilbert-base-uncased"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id
        )

        # Tokenize datasets and prepare labels
        def tokenize_function(examples):
            # Convert labels to numeric IDs
            labels = [label2id[label] for label in examples["intent_label"]]
            tokenized = tokenizer(
                examples["speech_turn"],
                padding="max_length",
                truncation=True,
                max_length=128
            )
            tokenized["labels"] = labels
            return tokenized
        
        tokenized_train = train_dataset.map(tokenize_function, batched=True)
        tokenized_val = val_dataset.map(tokenize_function, batched=True)
        
        # Set up training arguments
        training_args = TrainingArguments(
            output_dir="./intent_model",
            evaluation_strategy="epoch",
            save_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            num_train_epochs=3,
            weight_decay=0.01,
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
        )
        
        # Create trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_val,
            compute_metrics=lambda eval_pred: {"accuracy": (eval_pred.predictions.argmax(axis=1) == eval_pred.label_ids).mean()}
        )
        
        # Train the model
        logger.info("Starting model training")
        trainer.train()
        
        # Save the model
        logger.info(f"Saving model to {MODEL_SAVE_PATH}")
        trainer.save_model(str(MODEL_SAVE_PATH))
        tokenizer.save_pretrained(str(MODEL_SAVE_PATH))
        
        logger.info("Model training completed successfully")
        return tokenizer, model
    except Exception as e:
        logger.error(f"Error training intent model: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        sys.exit(1)

def load_or_train_models() -> Tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    """Load existing models or train new ones if needed"""
    try:
        if MODEL_SAVE_PATH.exists() and (MODEL_SAVE_PATH / "config.json").exists():
            logger.info(f"Loading existing models from {MODEL_SAVE_PATH}")
            tokenizer = AutoTokenizer.from_pretrained(str(MODEL_SAVE_PATH))
            model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_SAVE_PATH))
            return tokenizer, model
        else:
            logger.info("No existing models found, training new models")
            df = load_training_data()
            return train_intent_model(df)
    except Exception as e:
        logger.error(f"Error loading or training models: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        sys.exit(1)



# Initialize NLP pipelines
try:
    logger.info("Loading NLP pipelines...")
    
    # Load sentiment analysis pipeline with better model
    sentiment_analyzer = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        top_k=3
    )
    
    # Load emotion detection pipeline with better model
    emotion_analyzer = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=3
    )
    
    # Load NER pipeline with better model
    ner_analyzer = pipeline(
        "ner",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple"
    )
    
    # Load or train intent classification models
    intent_tokenizer, intent_model = load_or_train_models()
    
    logger.info("All NLP pipelines loaded successfully")
except Exception as e:
    logger.error(f"Failed to load NLP pipelines: {str(e)}")
    logger.error(f"Traceback: {traceback.format_exc()}")
    sys.exit(1)

def get_context_features(text: str) -> dict:
    """
    Extract contextual features from text using multiple NLP models.
    
    Args:
        text: The text to analyze
        
    Returns:
        Dictionary of contextual features
    """
    features = {}
    
    try:
        # Get sentiment analysis with confidence scores
        sentiment_results = sentiment_analyzer(text)
        features['sentiment'] = {
            'label': sentiment_results[0]['label'],
            'score': float(sentiment_results[0]['score']),
            'all_scores': {s['label']: float(s['score']) for s in sentiment_results}
        }
        
        # Get emotion analysis with confidence scores
        emotion_results = emotion_analyzer(text)
        features['emotion'] = {
            'label': emotion_results[0]['label'],
            'score': float(emotion_results[0]['score']),
            'all_scores': {s['label']: float(s['score']) for s in emotion_results}
        }
        
        # Get named entities with confidence scores
        entities = ner_analyzer(text)
        features['entities'] = {
            'count': len(entities),
            'types': list(set(e['entity_group'] for e in entities)),
            'words': [e['word'] for e in entities]
        }
        
        # Calculate text complexity features
        words = text.split()
        features['text_complexity'] = {
            'word_count': len(words),
            'avg_word_length': sum(len(w) for w in words) / len(words) if words else 0,
            'has_numbers': any(c.isdigit() for c in text),
            'has_caps': any(c.isupper() for c in text),
            'has_special_chars': any(not c.isalnum() for c in text)
        }
        
        return features
    except Exception as e:
        logger.error(f"Error in get_context_features: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        # Return default features if analysis fails
        return {
            'sentiment': {'label': 'NEUTRAL', 'score': 0.5, 'all_scores': {'NEUTRAL': 0.5}},
            'emotion': {'label': 'neutral', 'score': 0.5, 'all_scores': {'neutral': 0.5}},
            'entities': {'count': 0, 'types': [], 'words': []},
            'text_complexity': {
                'word_count': len(text.split()),
                'avg_word_length': 0,
                'has_numbers': False,
                'has_caps': False,
                'has_special_chars': False
            }
        }

def classify_intent(text: str) -> Tuple[Optional[str], float]:
    """
    First step: Classify the intent of the speech.
    
    Args:
        text: The text to classify
        
    Returns:
        Tuple of (intent, confidence)
    """
    try:
        # Get contextual features
        features = get_context_features(text)
        
        # Prepare input with context
        context_text = f"{features['sentiment']['label']} {features['emotion']['label']} {text}"
        inputs = intent_tokenizer(
            context_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )
        
        # Get intent classification
        outputs = intent_model(**inputs)
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=1)
        probs = probabilities[0].detach().numpy()
        prediction = np.argmax(probs)
        confidence = probs[prediction]
        
        # Get the intent label
        intent_label = intent_model.config.id2label[prediction]
        
        # Adjust confidence based on context
        context_confidence = (
            features['sentiment']['score'] +
            features['emotion']['score'] +
            (1.0 if features['entities']['count'] > 0 else 0.5)
        ) / 3.0
        
        final_confidence = (confidence + context_confidence) / 2.0
        
        logger.info(f"Intent prediction: {intent_label} with confidence {final_confidence:.2f}")
        logger.info(f"Additional context - Sentiment: {features['sentiment']['label']} ({features['sentiment']['score']:.2f})")
        logger.info(f"Emotion: {features['emotion']['label']} ({features['emotion']['score']:.2f})")
        logger.info(f"Named entities: {features['entities']['types']}")
        
        if final_confidence < CONFIDENCE_THRESHOLD:
            logger.warning(f"Confidence {final_confidence:.2f} below threshold {CONFIDENCE_THRESHOLD}")
            return None, 0.0
            
        return intent_label, final_confidence
    except Exception as e:
        logger.error(f"Error during intent classification: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return None, 0.0

def assess_severity(text: str, intent: str) -> Optional[str]:
    """
    Second step: Assess the severity of the intent.
    
    Args:
        text: The text to analyze
        intent: The classified intent
        
    Returns:
        The severity level (Low, Medium, High)
    """
    try:
        # Get contextual features
        features = get_context_features(text)
        
        # Map intents to severity levels based on force levels
        intent_to_severity = {
            "OutOfBounds": "Low",
            "ComplianceCommand": "Low",
            "VerbalWarning": "Medium",
            "ThreatToUseLessLethalForce": "Medium",
            "ThreatToUseLethalForce": "High"
        }
        
        # Get base severity from intent
        base_severity = intent_to_severity.get(intent, "Low")
        
        # Calculate context-based adjustments
        sentiment_score = features['sentiment']['score']
        emotion_score = features['emotion']['score']
        entity_score = min(1.0, features['entities']['count'] / 5.0)
        
        # Weight the adjustments based on confidence
        context_weight = (sentiment_score + emotion_score + entity_score) / 3.0
        
        # Adjust severity based on context
        if base_severity == "Low":
            if context_weight > 0.8 and features['sentiment']['label'] == 'NEGATIVE':
                return "Medium"
        elif base_severity == "Medium":
            if context_weight > 0.8 and features['emotion']['label'] in ['anger', 'fear']:
                return "High"
            elif context_weight < 0.3 and features['sentiment']['label'] == 'POSITIVE':
                return "Low"
        elif base_severity == "High":
            if context_weight < 0.3 and features['emotion']['label'] in ['joy', 'calm']:
                return "Medium"
        
        logger.info(f"Severity assessment: {base_severity}")
        logger.info(f"Context weights - Sentiment: {sentiment_score:.2f}, Emotion: {emotion_score:.2f}, Entities: {entity_score:.2f}")
        
        return base_severity
    except Exception as e:
        logger.error(f"Error during severity assessment: {str(e)}")
        return None
    


def is_silent(audio_chunk: np.ndarray, silence_threshold: float = SILENCE_THRESHOLD) -> bool:
    """Check if an audio chunk is silent."""
    return np.max(np.abs(audio_chunk)) < silence_threshold

def preprocess_audio(audio_data: np.ndarray) -> np.ndarray:
    """Preprocess audio data to improve quality."""
    try:
        logger.debug(f"Preprocessing audio data. Shape: {audio_data.shape}, dtype: {audio_data.dtype}")
        
        if np.isnan(audio_data).any():
            logger.warning("Audio data contains NaN values")
            audio_data = np.nan_to_num(audio_data)
        
        if len(audio_data) == 0:
            raise ValueError("Empty audio data")
        
        # Convert to mono if stereo
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
            
        # Normalize audio
        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            audio_data = audio_data / max_val
            
        # Apply voice activity detection
        def compute_energy(signal, window_size=1024):
            energy = []
            for i in range(0, len(signal), window_size):
                window = signal[i:i+window_size]
                if len(window) > 0:
                    energy.append(np.sum(window**2))
            return np.array(energy)
            
        energy = compute_energy(audio_data)
        energy_threshold = np.mean(energy) + 2 * np.std(energy)
        is_voice = energy > energy_threshold
        
        # Apply noise reduction
        if len(audio_data) >= 1024:
            # Apply spectral subtraction
            fft_size = 1024
            hop_size = fft_size // 4
            
            # Compute spectrogram
            stft = np.array([np.fft.rfft(audio_data[i:i+fft_size] * np.hanning(fft_size))
                           for i in range(0, len(audio_data)-fft_size, hop_size)])
            
            # Estimate noise floor
            noise_floor = np.percentile(np.abs(stft), 25, axis=0)
            
            # Apply spectral subtraction
            magnitude = np.abs(stft)
            phase = np.angle(stft)
            magnitude = np.maximum(magnitude - noise_floor, 0)
            
            # Reconstruct signal
            stft = magnitude * np.exp(1j * phase)
            audio_data = np.zeros(len(audio_data))
            for i, frame in enumerate(range(0, len(audio_data)-fft_size, hop_size)):
                audio_data[frame:frame+fft_size] += np.fft.irfft(stft[i]) * np.hanning(fft_size)
            
            # Normalize again after processing
            max_val = np.max(np.abs(audio_data))
            if max_val > 0:
                audio_data = audio_data / max_val
        
        # Apply dynamic range compression
        threshold = 0.1
        ratio = 0.5
        mask = np.abs(audio_data) > threshold
        audio_data[mask] = np.sign(audio_data[mask]) * (
            threshold + (np.abs(audio_data[mask]) - threshold) * ratio
        )
        
        logger.debug(f"Audio preprocessing complete. Output shape: {audio_data.shape}")
        return audio_data
        
    except Exception as e:
        logger.error(f"Error in audio preprocessing: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return audio_data

def post_process_transcription(text: str) -> str:
    """
    Post-process the transcription to correct common errors and standardize terminology.
    
    Args:
        text: The raw transcription text
        
    Returns:
        The corrected and standardized text
    """
    try:
        # Common police terminology corrections
        corrections = {
            # Common misheard words
            "10-4": "ten-four",
            "10-20": "ten-twenty",
            "10-33": "ten-thirty-three",
            "10-78": "ten-seventy-eight",
            "10-99": "ten-ninety-nine",
            "roger": "roger that",
            "copy": "copy that",
            "affirmative": "affirmative",
            "negative": "negative",
            
            # Standardize commands
            "drop the weapon": "drop your weapon",
            "put your hands up": "put your hands up",
            "get on the ground": "get on the ground",
            "show me your hands": "show me your hands",
            "do not move": "do not move",
            "stay where you are": "stay where you are",
            
            # Correct common transcription errors
            "im": "I'm",
            "dont": "don't",
            "cant": "can't",
            "wont": "won't",
            "youre": "you're",
            "thats": "that's",
            "its": "it's",
            "hes": "he's",
            "shes": "she's",
            "were": "we're",
            "theyre": "they're",
            
            # Standardize numbers
            "one": "1",
            "two": "2",
            "three": "3",
            "four": "4",
            "five": "5",
            "six": "6",
            "seven": "7",
            "eight": "8",
            "nine": "9",
            "zero": "0"
        }
        
        # Apply corrections
        for wrong, correct in corrections.items():
            text = text.replace(wrong, correct)
            
        # Standardize punctuation
        text = text.replace(" .", ".")
        text = text.replace(" ,", ",")
        text = text.replace(" ?", "?")
        text = text.replace(" !", "!")
        
        # Capitalize first letter of each sentence
        sentences = text.split(". ")
        sentences = [sentence[0].upper() + sentence[1:] if sentence else "" for sentence in sentences]
        text = ". ".join(sentences)
        
        # Remove extra spaces
        text = " ".join(text.split())
        
        return text.strip()
    except Exception as e:
        logger.error(f"Error in post-processing transcription: {str(e)}")
        return text

def process_recording(audio_data: np.ndarray) -> None:
    """Process the complete recording: transcribe and check for escalation."""
    temp_file = None
    try:
        logger.info("Starting process_recording function")
        if len(audio_data) == 0:
            logger.warning("Received empty audio data")
            return
            
        if is_silent(audio_data):
            logger.debug("Recording was silent")
            return
            
        duration = len(audio_data) / SAMPLE_RATE
        logger.info(f"Audio duration: {duration:.2f} seconds")
        if duration < MIN_AUDIO_LENGTH:
            logger.warning(f"Recording too short ({duration:.2f}s), minimum required: {MIN_AUDIO_LENGTH}s")
            return
    
        logger.info(f"Processing recording. Audio shape: {audio_data.shape}, dtype: {audio_data.dtype}")
        
        audio_data = preprocess_audio(audio_data)
        logger.info("Audio preprocessing completed")

        temp_file = Path("temp_audio.wav")
        logger.info("Saving audio to temporary file...")
        wav.write(str(temp_file), SAMPLE_RATE, audio_data)
        
        if not temp_file.exists():
            raise FileNotFoundError("Failed to create temporary audio file")
        
        print("Transcribing...", end="", flush=True)
        logger.info("Starting transcription with Whisper model")
        
        # General law enforcement context with focus on accurate transcription
        initial_prompt = """This is a law enforcement officer speaking. The context involves:
        - Officer identification and introduction
        - Clear commands and instructions
        - Requests for compliance
        - Statements about weapons or threats
        - Emergency situations
        - Medical concerns
        - Requests for backup
        
        Focus on accurate transcription of:
        - Names and titles
        - Numbers and identifiers
        - Specific commands and instructions
        - Weapon-related terms
        - Emergency terminology
        
        The speaker may be:
        - Identifying themselves
        - Giving commands
        - Describing situations
        - Requesting assistance
        - Reporting status"""
        
        result = whisper_model.transcribe(
            str(temp_file),
            language="en",
            temperature=0.0,  # Keep deterministic output
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.6,
            logprob_threshold=-1.0,
            fp16=False,
            beam_size=5,  # Keep high for accuracy
            best_of=5,    # Keep high for accuracy
            patience=2,   # Keep high for accuracy
            initial_prompt=initial_prompt
        )
        
        transcribed_text = result["text"].strip()
        logger.debug(f"Raw transcription: {transcribed_text}")
        
        # Enhanced post-processing for general law enforcement terminology
        transcribed_text = post_process_transcription(transcribed_text)
        
        # General law enforcement corrections
        enforcement_corrections = {
            # Standardize commands
            "step out": "step out of the vehicle",
            "drop the gun": "drop your weapon",
            "drop the weapon": "drop your weapon",
            "show hands": "show me your hands",
            "hands up": "put your hands up",
            "get down": "get on the ground",
            "don't move": "do not move",
            "stay there": "stay where you are",
            
            # Standardize officer identification
            "i'm officer": "I am officer",
            "i am officer": "I am officer",
            "this is officer": "I am officer",
            "officer speaking": "officer",
            
            # Standardize emergency terms
            "medical emergency": "medical emergency",
            "need backup": "requesting backup",
            "need assistance": "requesting assistance",
            "officer down": "officer down",
            
            # Standardize weapon terms
            "gun": "weapon",
            "firearm": "weapon",
            "pistol": "weapon",
            "rifle": "weapon"
        }
        
        for wrong, correct in enforcement_corrections.items():
            transcribed_text = transcribed_text.replace(wrong, correct)
        
        logger.debug(f"Post-processed transcription: {transcribed_text}")
        
        if transcribed_text:
            print(f"\rTranscribed: {transcribed_text}")
            logger.info(f"Complete transcription: {transcribed_text}")
            
            # Two-step classification
            intent, intent_confidence = classify_intent(transcribed_text)
            if intent:
                severity = assess_severity(transcribed_text, intent)
            else:
                severity = None
            
            # Add to transcript
            transcript_manager.add_entry(transcribed_text, intent, severity)
            
            # Send transcript update to web interface
            try:
                response = requests.post(
                    'http://127.0.0.1:8080/add_transcript',
                    json={
                        'text': transcribed_text,
                        'intent': intent,
                        'severity': severity
                    },
                    timeout=2  # Reduced timeout
                )
                if response.status_code != 200:
                    logger.warning(f"Failed to send transcript update. Status code: {response.status_code}")
            except requests.exceptions.RequestException as e:
                logger.warning(f"Web interface not available: {str(e)}")
        
            if intent is not None:
                print(f"Predicted Intent: {intent} (Severity: {severity})")
                
                if severity == "High":
                    incident_summary = transcript_manager.generate_summary()
                    print(f"\n⚠️ {incident_summary}")
                    logger.warning(incident_summary)
                    
                    try:
                        encoded_message = quote(incident_summary)
                        response = requests.get(
                            f'http://127.0.0.1:8080/alert/{encoded_message}',
                            timeout=2  # Reduced timeout
                        )
                        if response.status_code != 200:
                            logger.warning(f"Failed to send alert. Status code: {response.status_code}")
                    except requests.exceptions.RequestException as e:
                        logger.warning(f"Web interface not available: {str(e)}")
            else:
                logger.debug("No intent predicted for transcribed text")
        else:
            logger.warning("No text was transcribed from the audio")
        
    except Exception as e:
        logger.error(f"Error processing recording: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
    finally:
        if temp_file and temp_file.exists():
            try:
                temp_file.unlink()
            except Exception as e:
                logger.error(f"Error deleting temporary file: {str(e)}")

def record_audio() -> None:
    """Record audio while space is pressed and process after release."""
    logger.info("Starting audio recording system. Press and hold SPACE to record, release to process.")
    logger.info("Press Ctrl+C to exit the program.")
    
    check_audio_devices()
    transcript_manager.start_new_incident()
    
    recording = False
    q = queue.Queue()
    audio_data = []
    
    def on_press(key):
        nonlocal recording, q, audio_data
        try:
            if key == keyboard.Key.space and not recording:
                recording = True
                print("\nRecording... (Release SPACE to stop)")
                q = queue.Queue()
                audio_data = []
        except Exception as e:
            logger.error(f"Error in key press handler: {str(e)}")
    
    def on_release(key):
        nonlocal recording, audio_data
        try:
            if key == keyboard.Key.space and recording:
                recording = False
                print("Processing recording...")
                logger.info("Space bar released, starting processing")
                if audio_data:
                    logger.info(f"Collected {len(audio_data)} audio chunks")
                    if len(audio_data) < 2:
                        logger.warning("Recording too short, ignoring")
                        return
                    complete_audio = np.concatenate(audio_data)
                    logger.info(f"Complete audio shape: {complete_audio.shape}")
                    process_recording(complete_audio)
                else:
                    logger.warning("No audio data collected")
            elif key == keyboard.Key.esc:
                return False
        except Exception as e:
            logger.error(f"Error in key release handler: {str(e)}")
            logger.error(f"Traceback: {traceback.format_exc()}")
    
    def audio_callback(indata: np.ndarray, frames: int, time: dict, status: sd.CallbackFlags) -> None:
        if status:
            logger.warning(f"Audio callback status: {status}")
        if recording:
            q.put(indata.copy())


    try:
        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()
        
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=audio_callback,
            blocksize=int(SAMPLE_RATE * 0.1)
        ):
            logger.debug("Audio stream started")
            while listener.running:
                try:
                    if recording:
                        data = q.get(timeout=0.1)
                        audio_data.append(data)
                except queue.Empty:
                    continue
                except Exception as e:
                    logger.error(f"Error processing audio: {str(e)}")
                    break
    
    except Exception as e:
        logger.error(f"Error in audio recording: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
    finally:
        if 'listener' in locals():
            listener.stop()
        sd.stop()

if __name__ == "__main__":
    try:
        print("Starting model training...")
        # Force model training by removing existing model
        if MODEL_SAVE_PATH.exists():
            import shutil
            shutil.rmtree(MODEL_SAVE_PATH)
            print("Removed existing model to force retraining")
        
        # Train the model
        df = load_training_data()
        tokenizer, model = train_intent_model(df)
        print("Model training completed successfully")
        
        print("\nStarting audio recognition system...")
        print("Press and hold SPACE to record, release to process.")
        print("Press ESC to quit.")
        record_audio()
    except KeyboardInterrupt:
        print("\nShutting down...")
    except Exception as e:
        logger.error(f"Main error: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
    finally:
        sd.stop() 


