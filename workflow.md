flowchart TD
    A[User Opens Website] --> B[Select Module]
    B --> C{Choose Feature}

    C -->|Sign Language| D[Camera Input]
    C -->|Speech| E[Microphone Input]
    C -->|Braille| F[Braille Image]
    C -->|OCR| G[Document Image]

    D --> H[OpenCV + MediaPipe]
    E --> I[Whisper STT]
    F --> J[Braille Recognition]
    G --> K[EasyOCR]

    H --> L[TensorFlow Model]
    I --> M[Sign Video Generator]
    J --> N[Text Output]
    K --> O[Extracted Text]

    L --> P[Text]
    M --> P
    N --> P
    O --> P

    P --> Q[IndicTrans2 Translation]
    Q --> R[Text-to-Speech]
    R --> S[Final Accessible Output]