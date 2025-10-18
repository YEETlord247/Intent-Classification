# Use-of-Force Intent-Based Event Recognition


An advanced natural language processing pipeline for detecting officer intent, escalation, and behavioral context from dispatch transcripts. Designed for law enforcement analytics and real-time monitoring.


## Overview
This system analyzes police dispatch transcripts using deep learning models to classify event intent levels (neutral, escalation, or de-escalation). Integrated with a dashboard to visualize incident distributions across geographic regions.


## Architecture
1. **Text Input** – Transcribed audio logs from dispatch centers  
2. **Preprocessing** – Cleaning, tokenization, and entity tagging  
3. **Intent Classification** – Fine-tuned BERT Transformer model  
4. **Visualization** – Flask + Plotly dashboard with location clustering and severity filters  


## Key Features
- Multi-class text classification of intent and escalation behavior  
- Contextual data expansion with paraphrased synthetic samples  
- Two-step UI for model monitoring and manual override  
- Interactive dashboard for querying incidents by severity or location  
- Continuous retraining loop for improved model performance over time  


## Tech Stack
Python, PyTorch, Transformers (BERT, RoBERTa), Flask, Plotly, Pandas, NumPy, JSON APIs


## Setup