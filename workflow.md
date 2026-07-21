                                     ┌──────────────────────────────┐
                                     │        USER INTERFACE         │
                                     │ (React + Tailwind CSS)       │
                                     └──────────────┬───────────────┘
                                                    │
                                                    ▼
                                 ┌────────────────────────────────────┐
                                 │ Select Accessibility Service       │
                                 └──────────────┬─────────────────────┘
                                                │
      ┌──────────────────────────┬──────────────┼──────────────┬─────────────────────────┐
      │                          │              │              │                         │
      ▼                          ▼              ▼              ▼                         ▼
┌──────────────┐          ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│Sign Language │          │ Speech to    │ │ Braille      │ │ OCR Document │ │ Language     │
│Recognition   │          │ Sign         │ │ Recognition  │ │ Reader       │ │ Translation  │
└──────┬───────┘          └──────┬───────┘ └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
       │                         │                │                │                │
       ▼                         ▼                ▼                ▼                ▼
 Webcam Input              Microphone Input   Camera/Image     Image Upload      Text Input
       │                         │                │                │                │
       ▼                         ▼                ▼                ▼                ▼
┌────────────────┐       ┌────────────────┐ ┌────────────────┐ ┌────────────────┐ ┌────────────────┐
│ OpenCV         │       │ Whisper        │ │ OpenCV         │ │ OpenCV         │ │ IndicTrans2    │
│ Preprocessing  │       │ Speech-to-Text │ │ Image Process  │ │ Image Process  │ │ Translation    │
└──────┬─────────┘       └──────┬─────────┘ └──────┬─────────┘ └──────┬─────────┘ └──────┬─────────┘
       │                         │                │                │                │
       ▼                         ▼                ▼                ▼                ▼
┌────────────────┐       ┌────────────────┐ ┌────────────────┐ ┌────────────────┐
│ MediaPipe      │       │ Sentence Split │ │ Braille Cell   │ │ EasyOCR        │
│ Hand Detection │       │                │ │ Detection      │ │ Text Detection │
└──────┬─────────┘       └──────┬─────────┘ └──────┬─────────┘ └──────┬─────────┘
       │                         │                │                │
       ▼                         ▼                ▼                ▼
┌────────────────┐       ┌────────────────┐ ┌────────────────┐ ┌────────────────┐
│ TensorFlow     │       │ Sign Database  │ │ TensorFlow     │ │ Extracted Text │
│ Gesture Model  │       │ (ISL / ASL)    │ │ Braille Model  │ │                │
└──────┬─────────┘       └──────┬─────────┘ └──────┬─────────┘ └──────┬─────────┘
       │                         │                │                │
       └──────────────┬──────────┴────────┬───────┴────────┬───────┘
                      │                   │                │
                      ▼                   ▼                ▼
               ┌───────────────────────────────────────────────┐
               │          Django REST API Backend              │
               │      (Request Processing & AI Services)       │
               └───────────────────┬───────────────────────────┘
                                   │
                                   ▼
                     ┌─────────────────────────────────┐
                     │     PostgreSQL Database         │
                     │ • User Data                     │
                     │ • Prediction Logs              │
                     │ • Translation History          │
                     │ • Uploaded Files               │
                     └─────────────────┬──────────────┘
                                       │
                                       ▼
                    ┌───────────────────────────────────────┐
                    │          Output Generation            │
                    │                                       │
                    │ ✔ Recognized Text                    │
                    │ ✔ Sign Language Video                │
                    │ ✔ Speech Output (pyttsx3)            │
                    │ ✔ Translated Text                    │
                    │ ✔ OCR/Braille Text                  │
                    └─────────────────┬─────────────────────┘
                                      │
                                      ▼
                           ┌───────────────────────┐
                           │    User Receives      │
                           │ • Text               │
                           │ • Voice              │
                           │ • Sign Animation     │
                           └───────────────────────┘