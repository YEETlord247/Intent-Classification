USE-OF-FORCE: INTENT-BASED EVENT RECOGNITION SYSTEM
------------------------------------------------------------
A natural language processing (NLP) pipeline designed to classify 
officer intent and escalation behavior from real-world police 
dispatch transcripts.
Developed at Axon Enterprises by Utkarsh Rai.

------------------------------------------------------------
OVERVIEW
------------------------------------------------------------
The Intent-Based Event Recognition System analyzes dispatch 
transcripts to infer behavioral context — determining whether an 
interaction is calm, assertive, or escalating. 
Unlike event detection, which identifies the presence of a 
use-of-force incident, this pipeline evaluates *why and how* 
language escalates or de-escalates during a conversation.

The system uses fine-tuned transformer models to process 
transcribed audio, classify intent levels, and visualize results 
through an interactive dashboard for analysts and supervisors.

------------------------------------------------------------
SYSTEM ARCHITECTURE
------------------------------------------------------------
Text Input (dispatch transcript)
   ↓
Data Cleaning & Tokenization
   ↓
Fine-Tuned BERT / RoBERTa Model (intent classification)
   ↓
Classification Results (neutral / assertive / escalating)
   ↓
Flask + Plotly Dashboard (visualization and review)

Core modules:
1. Data ingestion and cleaning
2. Text classification using transformers
3. Dashboard interface for geospatial visualization
4. Continuous retraining and model monitoring framework

------------------------------------------------------------
KEY FEATURES
------------------------------------------------------------
- Multi-class BERT-based text classification (neutral, assertive, escalating)
- Contextual data augmentation using paraphrase generation
- Flask + Plotly web dashboard for real-time visualization
- Two-step dispatch UI for inference review and correction
- Model retraining scripts with live accuracy tracking
- Modular pipeline for integration with other Axon ML systems

------------------------------------------------------------
TECH STACK
------------------------------------------------------------
Languages: Python 3.10+
Core Libraries: PyTorch, Transformers (BERT, RoBERTa)
Visualization: Flask, Plotly, Pandas
Data Tools: NumPy, Scikit-learn, JSON, argparse
Infrastructure: GPU acceleration for training/inference

------------------------------------------------------------
REPOSITORY STRUCTURE
------------------------------------------------------------
intent_classification/
 ├── train_model.py              (Model training script)
 ├── evaluate_model.py           (Evaluation + metrics)
 ├── clean_dataset.py            (Dataset cleaning utilities)
 ├── expand_dataset.py           (Paraphrase augmentation)
 ├── uof_dispatch_ui_new.py      (Primary Flask dashboard)
 ├── monitor_training.py         (Training performance monitor)
 ├── map_interface.py            (Geo-visualization component)
 └── README.txt

------------------------------------------------------------
SETUP INSTRUCTIONS
------------------------------------------------------------
1. Prerequisites
   - Python >= 3.8
   - GPU-enabled environment recommended
   - Pretrained BERT weights (Hugging Face Transformers)

2. Installation
   git clone <repo-url>
   cd intent_classification
   pip install -r requirements_intent.txt

3. Data Preparation
   - Place labeled transcripts in /dataset
   - Run clean_dataset.py and expand_dataset.py for preprocessing

4. Training
   python train_model.py

5. Evaluation
   python evaluate_model.py

6. Launch Dashboard
   python uof_dispatch_ui_new.py

------------------------------------------------------------
USAGE
------------------------------------------------------------
1. Upload cleaned transcripts or connect live transcription feed.
2. The system classifies each utterance into intent categories.
3. Dashboard displays real-time geographic distribution and severity.
4. Analysts can manually override or flag low-confidence results.

------------------------------------------------------------
PERFORMANCE BENCHMARKS
------------------------------------------------------------
Classification Accuracy:        ~93%
Training Time (GPU):             ~45 minutes per epoch
Latency (per sample):            ~400 ms
Dataset Size (after expansion):  ~15,000 transcripts
Visualization Refresh Rate:      Real-time (<1 second delay)

------------------------------------------------------------
DESIGN HIGHLIGHTS
------------------------------------------------------------
- Modular codebase with clearly separated training, inference, and visualization
- Uses contextual embeddings to improve classification reliability
- Built-in monitoring for loss, F1-score, and accuracy curves
- Flask front-end integrated with live database of classified events
- REST endpoints allow integration with external analytics dashboards

------------------------------------------------------------
EXAMPLE OUTPUT
------------------------------------------------------------
Input:
   "We need backup now. The subject is resisting arrest."
Model Output:
   Intent = "Escalating" (Confidence: 0.94)

Input:
   "Good evening, sir. May I see your license and registration?"
Model Output:
   Intent = "Calm" (Confidence: 0.98)

------------------------------------------------------------
FUTURE WORK
------------------------------------------------------------
- Expand dataset with real dispatch logs for improved generalization
- Integrate audio emotion recognition for multimodal intent inference
- Deploy as an internal Axon analytics API with REST and WebSocket endpoints
- Add multi-language support and context-aware retraining pipeline

------------------------------------------------------------
AUTHOR
------------------------------------------------------------
Utkarsh Rai
R&D Intern — Axon Enterprises
Email: rai.utkarsh2007@gmail.com
LinkedIn: linkedin.com/in/utkarsh-rai-7249611b6
