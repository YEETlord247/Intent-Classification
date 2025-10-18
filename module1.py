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
from pathlib import Path
from typing import Optional, List
from urllib.parse import quote
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from scipy import signal
import openai
from datetime import datetime
from pynput import keyboard

# Configure logging with more detailed format
logging.basicConfig(
    level=logging.WARNING,  # Changed to WARNING level to reduce output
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
CONFIDENCE_THRESHOLD = 0.70  # Lowered from 0.95 to 0.70 to get more predictions
MODEL_PATH = Path("./uof_model")
MIN_AUDIO_LENGTH = 0.5  # Minimum audio length in seconds

# OpenAI Configuration
OPENAI_API_KEY = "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"  # Replace with your API key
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
        
    def add_entry(self, text: str, force_level: Optional[int] = None):
        """Add a new entry to the transcript"""
        timestamp = datetime.now()
        entry = {
            "timestamp": timestamp,
            "text": text,
            "force_level": force_level
        }
        self.transcript.append(entry)
        
    def get_formatted_transcript(self) -> str:
        """Get the transcript formatted for the AI summary"""
        if not self.transcript:
            return ""
            
        formatted = f"Incident started at {self.incident_start_time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        for entry in self.transcript:
            time_str = entry["timestamp"].strftime("%H:%M:%S")
            formatted += f"[{time_str}]: {entry['text']}\n"
        return formatted
        
    def generate_summary(self) -> str:
        """Generate a summary of the incident using OpenAI"""
        if not self.transcript:
            return "No incident data available."
            
        try:
            formatted_transcript = self.get_formatted_transcript()
            
            # Prepare the prompt for OpenAI
            prompt = f"""You are a police dispatcher receiving real-time updates. Based on the following transcript, provide a single sentence summary of the current situation. The summary MUST be 9 words or less.

Focus on:
1. The most recent action or event that requires immediate attention
2. Only facts explicitly stated in the transcript
3. What is happening right now, not past events
4. High-level information that other officers need to know

Do not:
1. Include the word "Alert:" or any other prefixes
2. Add assumptions or conclusions
3. Include force levels or technical details
4. Use past tense unless specifically stated

Transcript: {formatted_transcript}

Output only the factual summary and nothing else."""
            
            # Call OpenAI API using new syntax
            response = openai.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a police dispatcher providing real-time updates. Your summaries must be extremely concise (9 words or less) and focus only on the most recent, high-level event requiring immediate attention. Use only explicitly stated facts, no assumptions. Focus on what is happening right now."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=50,
                temperature=0.1  # Lowered for more factual output
            )
            
            summary = response.choices[0].message.content.strip()
            # Remove any "Alert:" prefix if it somehow got included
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

# Load models with error handling
try:
    logger.info("Loading Whisper model...")
    whisper_model = whisper.load_model("tiny")  # Changed from "small" to "tiny" for faster processing
    
    logger.info(f"Loading DistilBERT model from {MODEL_PATH}...")
    if not MODEL_PATH.exists():
        logger.error(f"Model path does not exist: {MODEL_PATH}")
        sys.exit(1)
        
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_PATH)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
    logger.info("All models loaded successfully")
except Exception as e:
    logger.error(f"Failed to load models: {str(e)}")
    logger.error(f"Traceback: {traceback.format_exc()}")
    sys.exit(1)

def classify_speech(text: str) -> Optional[int]:
    """
    Classify the given text using the DistilBERT model.
    
    Args:
        text: The text to classify
        
    Returns:
        The predicted class (int)
    """
    try:
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
        outputs = model(**inputs)
        
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=1)
        probs = probabilities[0].detach().numpy()
        prediction = np.argmax(probs)
        confidence = probs[prediction]
        
        logger.info(f"Classification probabilities: {probs}")
        logger.info(f"Classified text '{text}' as level {prediction} with confidence {confidence:.2f}")
        
        if confidence < CONFIDENCE_THRESHOLD:
            logger.warning(f"Confidence {confidence:.2f} below threshold {CONFIDENCE_THRESHOLD}")
            return None
            
        return prediction
    except Exception as e:
        logger.error(f"Error during classification: {str(e)}")
        return None

def is_silent(audio_chunk: np.ndarray, silence_threshold: float = SILENCE_THRESHOLD) -> bool:
    """
    Check if an audio chunk is silent.
    
    Args:
        audio_chunk: The audio data to check
        silence_threshold: Maximum amplitude threshold for silence
        
    Returns:
        True if the audio is considered silent, False otherwise
    """
    return np.max(np.abs(audio_chunk)) < silence_threshold

def preprocess_audio(audio_data: np.ndarray) -> np.ndarray:
    """
    Preprocess audio data to improve quality.
    """
    try:
        logger.debug(f"Preprocessing audio data. Shape: {audio_data.shape}, dtype: {audio_data.dtype}")
        
        # Check for invalid values
        if np.isnan(audio_data).any():
            logger.warning("Audio data contains NaN values")
            audio_data = np.nan_to_num(audio_data)
        
        if len(audio_data) == 0:
            raise ValueError("Empty audio data")
            
        # Check if audio is too short for processing
        min_audio_length = 32  # Minimum length for filtering (2x filter order)
        if len(audio_data) < min_audio_length:
            logger.debug(f"Audio too short ({len(audio_data)} samples), skipping filtering")
            # Just normalize short audio chunks
            max_val = np.max(np.abs(audio_data))
            if max_val > 0:
                audio_data = audio_data / max_val
            return audio_data
            
        # Normalize audio
        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            audio_data = audio_data / max_val
        
        # Apply noise reduction using a simple high-pass filter
        try:
            # Use lower order filter for shorter chunks
            filter_order = min(2, len(audio_data) // 16)  # Adaptive filter order
            b, a = signal.butter(filter_order, 100/(SAMPLE_RATE/2), 'highpass')
            audio_data = signal.filtfilt(b, a, audio_data)
        except ValueError as e:
            logger.warning(f"Filtering failed: {str(e)}, skipping filter")
        
        # Apply slight compression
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
        return audio_data  # Return original audio if preprocessing fails

def process_recording(audio_data: np.ndarray) -> None:
    """
    Process the complete recording: transcribe and check for escalation.
    """
    temp_file = None
    try:
        if len(audio_data) == 0:
            logger.warning("Received empty audio data")
            return
            
        if is_silent(audio_data):
            logger.debug("Recording was silent")
            return
            
        # Check if recording is too short
        duration = len(audio_data) / SAMPLE_RATE
        if duration < MIN_AUDIO_LENGTH:
            logger.warning(f"Recording too short ({duration:.2f}s), minimum required: {MIN_AUDIO_LENGTH}s")
            return
    
        logger.debug(f"Processing recording. Audio shape: {audio_data.shape}, dtype: {audio_data.dtype}")
        
        # Preprocess audio
        audio_data = preprocess_audio(audio_data)

        # Save audio to temporary file
        temp_file = Path("temp_audio.wav")
        logger.debug("Saving audio to temporary file...")
        wav.write(str(temp_file), SAMPLE_RATE, audio_data)
        
        if not temp_file.exists():
            raise FileNotFoundError("Failed to create temporary audio file")
        
        print("Transcribing...", end="", flush=True)
        
        # Transcribe complete recording with optimized settings
        logger.debug("Starting transcription...")
        result = whisper_model.transcribe(
            str(temp_file),
            language="en",
            temperature=0.0,
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.6,
            logprob_threshold=-1.0,
            fp16=False,  # Disable FP16 for better compatibility
            beam_size=1,  # Reduce beam size for faster processing
            best_of=1,    # Reduce number of candidates
            patience=1,   # Reduce patience for faster processing
            initial_prompt="This is a police use of force incident. Focus on force levels and threats."
        )
        
        transcribed_text = result["text"].strip()
        logger.debug(f"Transcription result: {transcribed_text}")
        
        if transcribed_text:
            print(f"\rTranscribed: {transcribed_text}")
            logger.info(f"Complete transcription: {transcribed_text}")
            
            # Classify the speech
            predicted_level = classify_speech(transcribed_text)
            
            # Add to transcript
            transcript_manager.add_entry(transcribed_text, predicted_level)
            
            # Send transcript update to web interface
            try:
                response = requests.post(
                    'http://127.0.0.1:8080/add_transcript',
                    json={
                        'text': transcribed_text,
                        'force_level': int(predicted_level) if predicted_level is not None else None
                    },
                    timeout=5  # Add timeout
                )
                if response.status_code != 200:
                    logger.error(f"Failed to send transcript update. Status code: {response.status_code}")
            except requests.exceptions.RequestException as e:
                logger.error(f"Failed to send transcript update to web interface: {str(e)}")
        
            if predicted_level is not None:
                print(f"Predicted Use of Force Level: {predicted_level}")
                
                if predicted_level >= 3:
                    # Generate summary
                    incident_summary = transcript_manager.generate_summary()
                    print(f"\n⚠️ {incident_summary}")
                    logger.warning(incident_summary)
                    
                    # Send alert to web interface
                    try:
                        encoded_message = quote(incident_summary)
                        response = requests.get(
                            f'http://127.0.0.1:8080/alert/{encoded_message}',
                            timeout=5  # Add timeout
                        )
                        if response.status_code != 200:
                            logger.error(f"Failed to send alert. Status code: {response.status_code}")
                    except requests.exceptions.RequestException as e:
                        logger.error(f"Failed to send alert to web interface: {str(e)}")
            else:
                logger.debug("No force level predicted for transcribed text")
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
    
    # Check audio devices at startup
    check_audio_devices()
    
    # Start new incident tracking
    transcript_manager.start_new_incident()
    
    # Initialize variables for recording state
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
                if audio_data:
                    logger.debug(f"Collected {len(audio_data)} audio chunks")
                    if len(audio_data) < 2:  # At least 200ms of audio
                        logger.warning("Recording too short, ignoring")
                        return
                    complete_audio = np.concatenate(audio_data)
                    logger.debug(f"Complete audio shape: {complete_audio.shape}")
                    process_recording(complete_audio)
                else:
                    logger.warning("No audio data collected")
            elif key == keyboard.Key.esc:
                return False
        except Exception as e:
            logger.error(f"Error in key release handler: {str(e)}")
    
    def audio_callback(indata: np.ndarray, frames: int, time: dict, status: sd.CallbackFlags) -> None:
        if status:
            logger.warning(f"Audio callback status: {status}")
        if recording:
            q.put(indata.copy())
    

                             

    try:
        # Start keyboard listener
        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()
        
        # Start audio stream
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=audio_callback,
            blocksize=int(SAMPLE_RATE * 0.1)  # 100ms blocks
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
        print("Starting audio recognition system...")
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
