# FitGen AI

[![Python](https://img.shields.io/badge/language-Python-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![License: TBA](https://img.shields.io/badge/license-TBD-lightgrey)](#license)

An LLM-powered, cloud–edge workout recommendation system integrating Huawei Cloud ModelArts and mobile-first Android client to deliver personalized, explainable training plans.

---

## ✨ Highlights

- Personalized workout plans tailored to users' schedule, fitness level, and goals.
- LLM-powered plan generation using DeepSeek models deployed on Huawei Cloud ModelArts.
- Cloud–edge integration leveraging Huawei Ascend AI infrastructure for efficient inference and scalable deployment.
- Mobile-first Android app (Kotlin + Jetpack Compose) for seamless plan generation, tracking, and feedback.
- Retrieval-Augmented Generation (RAG) with a structured exercise database for factual, grounded recommendations.

---

## 🚀 Quick Project Summary

FitGen AI generates human-readable workout programs by combining a domain-specific exercise database with an LLM that understands constraints such as available days per week, session length, and fitness level. The system is designed as a cloud-edge solution where heavy LLM inference runs on ModelArts and an Android client consumes the planned output with an intuitive UX.

---

## 🗂 Architecture Overview

1. Android (Kotlin + Jetpack Compose) — mobile client for user input, plan presentation, and progress tracking.
2. Backend (Python) — REST API compatible with OpenAI-style endpoints to orchestrate prompts, RAG, and plan generation.
3. LLM (DeepSeek) — deployed and served via Huawei Cloud ModelArts Studio on Ascend AI infrastructure.
4. Exercise DB + RAG — structured dataset of exercises, metadata, and constraints used to ground LLM outputs and improve accuracy.

---

## 💡 Features

- Generate weekly workout plans from natural language inputs (e.g., "4 days/week, 45 minutes/session, beginner, fat loss").
- Adjustable constraints: days per week, time per session, equipment, target muscle groups, and fitness experience.
- Explainable steps and progress suggestions to help users understand why a program was chosen.
- Mobile-first UX with offline-friendly display of cached plans.
- Cloud deployment recipes for ModelArts Studio.

---

## 🛠 Technology Stack

- AI/ML: DeepSeek LLM (ModelArts)
- Backend: Python (FastAPI / Flask — replace with your chosen framework)
- Frontend: Android (Kotlin + Jetpack Compose)
- Cloud: Huawei Cloud ModelArts, Ascend AI
- Data: Structured exercise DB + RAG index

---

## 👩‍💻 Project Team

- Azul, Kennrick G.
- Galicia, Nethanel Venedict C.
- Nobe, Eisen Matthew C.

Course: Foundations of AI with Huawei MindSpore and OpenHarmony OS — Mapúa University

---

## 🔧 Getting Started (Developer)

> NOTE: This project contains cloud-specific deployment steps for Huawei ModelArts. Local development can be done against a mocked backend or an OpenAI-compatible endpoint.

1. Clone the repository

```bash
git clone https://github.com/AzureBlu19/fitgen-ai.git
cd fitgen-ai
```

2. Create a Python virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate  # macOS / Linux
.venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

3. Configure environment

Create a .env file or set environment variables for:

- MODELARTS_ENDPOINT — ModelArts inference endpoint
- MODEL_API_KEY — credentials/token for ModelArts or your inference gateway
- DATABASE_URL — exercise DB connection string (if applicable)

4. Run the backend locally (example)

```bash
uvicorn app.main:app --reload
```

5. Android client

Open the `android/` module in Android Studio, sync Gradle, and run on an emulator or device.

---

## 📦 Deployment Notes

- Model training/inference: use Huawei ModelArts Studio to register and deploy DeepSeek models. Follow ModelArts docs for model packaging and endpoint creation.
- Edge caching: consider caching common plans on the mobile client to reduce inference calls and improve responsiveness.
- Security: keep API keys in secure vaults and use TLS for backend-client communication.

---

## 🧪 Project Timeline (Course Timeline)

- Week 1–2: Project setup & ModelArts deployment
- Week 3–4: Backend API integration & RAG index
- Week 5–6: Mobile UI development, testing & final polish

---

## 📁 Roadmap & Future Work

- Add user accounts, persistent progress tracking, and analytics
- Fine-tune domain-specific LLM on exercise/programming corpora
- Add more personalization signals (heart rate, wearable integrations)
- CI/CD for ModelArts deployments

---

## ⚖️ License

TBD — please add a license file (e.g., MIT, Apache-2.0) when ready.

---

## ✉️ Contact

Project lead: AzureBlu19 (https://github.com/AzureBlu19)

---

Thank you for checking out FitGen AI — contributions, feedback, and collaboration are welcome. Pull requests and issues are encouraged!