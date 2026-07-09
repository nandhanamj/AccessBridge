# 🌉 AccessBridge: AI-Powered Multimodal Accessibility Platform for Inclusive Communication

## 📌 Overview

AccessBridge is an AI-powered multimodal accessibility platform designed to promote inclusive communication and information accessibility for individuals with hearing, speech, and visual impairments.

The platform bridges the communication gap between differently abled individuals and the general public by integrating Computer Vision, Artificial Intelligence, Speech Processing, Natural Language Processing (NLP), Optical Character Recognition (OCR), and Braille Recognition into a unified solution.

AccessBridge enables:

* Real-time Sign Language → Text/Speech translation
* Speech → Text → Sign Language conversion
* Braille → Text → Speech conversion
* OCR-based document reading for visually impaired users
* Multilingual support in English, Malayalam, and Hindi

The system aims to create a more accessible and inclusive environment by enabling seamless interaction and equal access to information.

---

## 🎯 Problem Statement

Communication barriers remain a significant challenge for individuals with hearing, speech, and visual impairments.

* Most people do not understand sign language.
* Deaf and mute individuals face difficulties communicating with non-sign-language users.
* Visually impaired users often struggle to access printed documents and public notices.
* Existing solutions are usually fragmented and address only a single accessibility challenge.

AccessBridge addresses these issues by providing a unified AI-powered accessibility platform.

---

## ✨ Key Features

### 🤟 Sign Language Recognition

* Real-time hand gesture detection using a camera
* Supports:

  * Indian Sign Language (ISL)
  * American Sign Language (ASL)
* Converts signs into:

  * Text
  * Speech

### 🎤 Speech-to-Sign Translation

* Captures spoken language
* Converts speech into text
* Displays corresponding sign language representations through sign videos

### ⠿ Braille Recognition

* Scans Braille documents using a camera
* Detects and recognizes Braille patterns
* Converts Braille into:

  * Digital Text
  * Voice Output

### 📄 OCR-Based Document Reader

* Extracts text from:

  * Books
  * Forms
  * Notices
  * Printed Documents
* Reads extracted content aloud using Text-to-Speech

### 🌍 Multilingual Support

Supports:

* English
* Malayalam
* Hindi

Language translation is handled automatically for better accessibility.

### 🔊 Text-to-Speech Assistance

* Converts recognized text into speech
* Provides audio feedback for visually impaired users

---

## 🏗️ System Architecture

```text
React + Tailwind CSS
           │
           ▼
     Django REST API
           │
 ┌─────────────────────┐
 │ Sign Recognition    │
 │ OpenCV + MediaPipe  │
 │ TensorFlow          │
 └─────────────────────┘
           │
 ┌─────────────────────┐
 │ Speech Processing   │
 │ Whisper             │
 │ pyttsx3             │
 └─────────────────────┘
           │
 ┌─────────────────────┐
 │ OCR Module          │
 │ EasyOCR             │
 └─────────────────────┘
           │
 ┌─────────────────────┐
 │ Braille Recognition │
 │ OpenCV + TensorFlow │
 └─────────────────────┘
           │
 ┌─────────────────────┐
 │ Translation Module  │
 │ IndicTrans2         │
 └─────────────────────┘
           │
           ▼
      PostgreSQL
```

---

## 🛠️ Technology Stack

### Frontend

| Technology         | Purpose              |
| ------------------ | -------------------- |
| React              | User Interface       |
| Tailwind CSS       | Responsive UI Design |
| Web Camera API     | Camera Access        |
| Media Recorder API | Audio Recording      |

### Backend

| Technology            | Purpose           |
| --------------------- | ----------------- |
| Django                | Backend Framework |
| Django REST Framework | REST APIs         |
| PostgreSQL            | Database          |

### Computer Vision

| Technology       | Purpose                 |
| ---------------- | ----------------------- |
| OpenCV           | Image Processing        |
| MediaPipe        | Hand Landmark Detection |
| TensorFlow/Keras | Gesture Classification  |

### Speech Processing

| Technology | Purpose        |
| ---------- | -------------- |
| Whisper    | Speech-to-Text |
| pyttsx3    | Text-to-Speech |

### OCR & Braille Recognition

| Technology | Purpose                  |
| ---------- | ------------------------ |
| EasyOCR    | Printed Text Recognition |
| OpenCV     | Braille Image Processing |
| TensorFlow | Braille Classification   |

### Language Translation

| Technology  | Purpose             |
| ----------- | ------------------- |
| IndicTrans2 | English ↔ Malayalam |
| IndicTrans2 | English ↔ Hindi     |

### Development Tools

* Visual Studio Code
* Git
* GitHub

---

## 📂 Project Structure

```text
AccessBridge/
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── backend/
│   ├── accessbridge/
│   ├── api/
│   ├── models/
│   ├── services/
│   └── manage.py
│
├── ai_modules/
│   ├── sign_recognition/
│   ├── speech_module/
│   ├── braille_recognition/
│   ├── ocr_module/
│   └── translation_module/
│
├── datasets/
│
├── media/
│   ├── sign_videos/
│   └── braille_samples/
│
├── docs/
│
└── README.md
```

---

## 🚀 Installation

### Clone Repository

```bash
git clone https://github.com/your-username/AccessBridge.git

cd AccessBridge
```

### Backend Setup

```bash
cd backend

python -m venv venv

source venv/bin/activate
```

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run migrations:

```bash
python manage.py migrate
```

Start server:

```bash
python manage.py runserver
```

---

### Frontend Setup

```bash
cd frontend

npm install

npm run dev
```

---

## 📊 Modules

### Module 1: Sign Language Recognition

Input:

* Webcam Feed

Output:

* Text
* Speech

Technologies:

* OpenCV
* MediaPipe
* TensorFlow

---

### Module 2: Speech-to-Sign Translation

Input:

* User Voice

Output:

* Text
* Sign Language Videos

Technologies:

* Whisper
* Sign Video Database

---

### Module 3: Braille Recognition

Input:

* Braille Image

Output:

* Text
* Voice

Technologies:

* OpenCV
* TensorFlow

---

### Module 4: OCR Reader

Input:

* Printed Document

Output:

* Extracted Text
* Voice Output

Technologies:

* EasyOCR
* pyttsx3

---

### Module 5: Language Translation

Input:

* Text

Output:

* English
* Malayalam
* Hindi

Technologies:

* IndicTrans2

---

## 🔮 Future Scope

* 3D Sign Language Avatar Generation
* Mobile Application Development
* Additional Regional Language Support
* Offline Edge Deployment
* AI-Powered Conversational Assistant
* Smart Glass Integration for Accessibility
* Real-Time Video Call Accessibility Features

---

## 👨‍💻 Team

**Project Title:** AccessBridge: AI-Powered Multimodal Accessibility Platform for Inclusive Communication

Developed as a Final Year B.Tech Computer Science Project.

---

## 📜 License

This project is developed for academic and research purposes.

Copyright © 2026 AccessBridge Team.