# 🌉 AccessBridge Team Structure (4 Members)

| Member | Role | Main Responsibility |
|---|---|---|
| 👤 Member 1 | AI/ML Lead | Sign Language Recognition (ASL Characters, ASL Words & ISL Characters) |
| 👤 Member 2 | AI + NLP Lead | Speech Processing, Translation & OCR |
| 👤 Member 3 | AI + Computer Vision Lead | Braille Recognition & Dataset Management |
| 👤 Member 4 | Full Stack Lead | React Frontend + Django Backend + System Integration |

---

# 👤 Member 1 — AI/ML Lead (Sign Language Recognition)

This member is responsible for developing the complete Sign Language Recognition system.

## Responsibilities

## Research

- Research ASL Character Recognition
- Research ASL Word Recognition
- Research ISL Character Recognition
- Study MediaPipe Hand Landmark Detection
- Study CNN-based Gesture Classification
- Evaluate and compare public sign language datasets

---

## Dataset Collection

Collect and organize datasets for:

- ASL Alphabets (A–Z)
- ASL Numbers (0–9)
- ASL Common Words
- ISL Alphabets (A–Z)
- ISL Numbers (1–9)

---

## Data Preparation

- Dataset organization
- Image preprocessing
- Image resizing
- Label mapping
- Train / Validation / Test split
- Dataset cleaning

---

## Feature Extraction

- Hand detection using MediaPipe
- Hand landmark extraction
- Landmark normalization
- Feature vector generation

---

## AI Model Development

Develop and train three independent AI models:

### Model 1 – ASL Character Recognition

- Alphabets (A–Z)
- Numbers (0–9)

### Model 2 – ASL Common Word Recognition

- Hello
- Thanks
- Left
- Right
- Taxi
- Other common words

### Model 3 – ISL Character Recognition

- Alphabets (A–Z)
- Numbers (1–9)

---

## Model Evaluation

- Accuracy evaluation
- Hyperparameter tuning
- Model optimization
- Performance comparison

---

## Deployment

- Save TensorFlow/Keras models
- Export label mappings
- Prepare AI models for Django integration

---

## Technologies

- OpenCV
- MediaPipe
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn

---

## Deliverables

```
ai_modules/
└── sign_recognition/
    ├── asl_characters/
    ├── asl_words/
    ├── isl_characters/
    ├── preprocessing/
    ├── utils/
    └── README.md
```

---

# 👤 Member 2 — AI + NLP Lead (Speech, Translation & OCR)

This member develops all Natural Language Processing and speech-related modules.

---

# Module A — Speech Recognition

## Tasks

- Whisper
- Audio Recording
- Speech-to-Text
- Audio Processing

---

# Module B — Language Translation

## Tasks

- IndicTrans2
- English
- Malayalam
- Hindi
- Translation APIs

---

# Module C — OCR

## Tasks

- EasyOCR
- Image Upload
- Printed Text Extraction
- OCR API Development

---

## Technologies

- Whisper
- EasyOCR
- IndicTrans2
- pyttsx3

---

## Deliverables

```
ai_modules/
├── speech_module/
├── translation_module/
└── ocr_module/
```

---

# 👤 Member 3 — AI + Computer Vision Lead (Braille Recognition & Dataset Management)

This member develops the Braille Recognition module and manages project datasets.

---

## Responsibilities

## Research

- Braille Dataset
- Braille Cell Detection
- Braille Recognition Techniques

---

## Development

- OpenCV preprocessing
- Braille segmentation
- Feature extraction
- TensorFlow classification

---

## Dataset Management

Maintain project datasets:

- ASL
- ISL
- Braille

---

## Additional Responsibilities

- Dataset cleaning
- Folder organization
- Documentation support

---

## Technologies

- OpenCV
- TensorFlow
- NumPy

---

## Deliverables

```
ai_modules/
└── braille_recognition/
    ├── dataset/
    ├── preprocessing/
    ├── train.py
    ├── predict.py
    └── model.keras
```

---

# 👤 Member 4 — Full Stack Lead (Frontend, Backend & Integration)

This member develops the user interface and backend services and integrates all AI modules.

---

# Frontend (React)

## Tasks

- Landing Page
- Dashboard
- Accessibility Modules
- Navigation
- Camera Interface
- Microphone Interface
- Image Upload
- Results UI
- Responsive Design

---

# Backend (Django)

## Tasks

- Django REST APIs
- Database
- Authentication (Optional)
- AI API Integration
- Model Loading
- Request Handling

---

# Database

- PostgreSQL
- User History
- OCR Logs
- Prediction Logs

---

# Integration

Connect:

```
Frontend
      ↓
Django Backend
      ↓
AI Modules
```

---

## Technologies

- React
- Tailwind CSS
- Django
- Django REST Framework
- PostgreSQL

---

## Deliverables

```
frontend/
backend/
api/
database/
```

---

# 📌 Shared Responsibilities (Everyone)

Every team member contributes to:

- GitHub commits
- Weekly meetings
- Documentation
- Literature Survey
- Testing
- Bug fixing
- Project Report
- Presentation (PPT)
- Demo Video
- Final Project Demonstration

---

# 📅 Development Plan

# Week 1

## Everyone

- Project Research
- Workflow Design
- System Architecture
- Dataset Collection
- Repository Setup

---

# Week 2

## Member 1

- Organize Sign Language Datasets
- Dataset Preprocessing
- MediaPipe Landmark Extraction

## Member 2

- Whisper Setup
- OCR Setup
- Translation Module Setup

## Member 3

- Braille Dataset Collection
- Braille Preprocessing

## Member 4

- React Project Setup
- Django Project Setup
- API Structure

---

# Week 3

## Member 1

- Train ASL Character Model
- Train ASL Word Model
- Train ISL Character Model

## Member 2

- Translation Module
- OCR APIs

## Member 3

- Braille Model Development

## Member 4

- Backend APIs
- Frontend Module Pages

---

# Week 4

## Member 1

- Model Optimization
- Accuracy Improvement
- Save Final Models

## Member 2

- Speech Integration
- Text-to-Speech

## Member 3

- Braille Testing

## Member 4

- Frontend Integration
- Backend Integration

---

# Week 5

## Everyone

- Integrate AI Modules
- End-to-End Testing
- Bug Fixing

---

# Week 6

## Everyone

- Final Testing
- Documentation
- Deployment Preparation
- Presentation Preparation