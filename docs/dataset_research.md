# Dataset Research

## Project: AccessBridge – AI-Powered Multimodal Accessibility Platform

This document summarizes the datasets evaluated for the Sign Language Recognition module of AccessBridge.

---

# Dataset 1

## Name

Hand Signs | ASL Hand Sign Data

## Purpose

ASL Character Recognition (Alphabets & Numbers)

## Source

Kaggle

## License

Open Database License (ODbL) / Database Contents License

## Classes

36 Classes

- A-Z
- 0-9

## Type

Image Classification Dataset

## Advantages

- Includes both alphabets and numbers
- Large number of images
- Multiple lighting conditions
- Different camera angles
- Suitable for CNN and MediaPipe-based recognition
- Well-organized folder structure

## Disadvantages

- Does not contain words
- Supports only American Sign Language (ASL)

## Decision

✅ Selected as the primary dataset for ASL alphabet and number recognition.

---

# Dataset 2

## Name

American Words Sign Language (AWSL)

## Purpose

ASL Common Word Recognition

## Source

Kaggle

## License

MIT License

## Classes

12 Classes

- Hello
- Thanks
- Excuse Me
- Here
- There
- Where
- Left
- Right
- Near
- Far
- Taxi
- Fare

## Type

Image Classification Dataset

## Advantages

- Contains complete sign language words
- Real hand gesture images
- Multiple viewpoints
- MIT License
- Useful for quick word recognition

## Disadvantages

- Limited vocabulary (12 words)
- Does not include alphabets or numbers

## Decision

✅ Selected for ASL common word recognition.

---

# Dataset 3

## Name

Indian Sign Language (ISL)

## Author

Prathum Arikeri

## Purpose

ISL Character Recognition (Alphabets & Numbers)

## Source

Kaggle

## License

CC BY-SA 4.0

## Classes

35 Classes

### Alphabets

A-Z

### Numbers

1-9

> Note:
> Number "0" is intentionally omitted because its ISL gesture is identical to the ASL representation.

## Type

Image Classification Dataset

## Advantages

- Supports Indian Sign Language
- Large dataset (~1200 images per class)
- Includes alphabets and numbers
- Proper open-source license
- Well-organized dataset
- Suitable for MediaPipe landmark extraction

## Disadvantages

- Does not include common ISL words
- Static gesture dataset only

## Decision

✅ Selected as the primary dataset for ISL alphabet and number recognition.

---

# Datasets Evaluated but Not Selected

## WLASL-2000

### Reason

- Designed for continuous sign language recognition
- Video-based dataset
- Requires sequence models (LSTM/Transformer)
- Outside the scope of Version 1

**Status:** Future Work

---

## ISL-CSLTR

### Reason

- Sentence-level video dataset
- Intended for continuous sign language translation
- Requires temporal deep learning models

**Status:** Future Work

---

## Earlier ISL Dataset (23 Classes)

### Reason

- Missing several alphabets
- Did not include numbers
- Less complete than the selected ISL dataset

**Status:** Rejected

---

# Final Dataset Selection

| Module | Selected Dataset |
|---------|------------------|
| ASL Alphabets & Numbers | Hand Signs \| ASL Hand Sign Data |
| ASL Common Words | American Words Sign Language (AWSL) |
| ISL Alphabets & Numbers | Indian Sign Language (Prathum Arikeri) |

---

# Future Dataset Expansion

The current implementation focuses on static sign recognition for Version 1 of AccessBridge.

Future versions of the project may include:

- Custom ISL Common Words Dataset
- Medical & Emergency Sign Vocabulary
- Educational Sign Vocabulary
- Continuous Sign Language Videos
- Sentence-Level Sign Language Recognition
- User-contributed Custom Gestures

These additional datasets can be integrated without changing the overall system architecture due to the modular AI model design.