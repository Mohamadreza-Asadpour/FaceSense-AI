<div align="center">

# 🧠 FaceSense AI

### An intelligent face-analysis console that runs in your browser, or on your own API.

Detect faces, read expressions, estimate age and gender, and check whether two portraits show the same person.
Drop in a photo and watch a live neural pipeline do the work, step by step.

![JavaScript](https://img.shields.io/badge/Frontend-Vanilla_JS-F7DF1E?logo=javascript&logoColor=black)
![TensorFlow.js](https://img.shields.io/badge/In--browser_AI-face--api.js_%2B_TensorFlow.js-FF6F00?logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)
![DeepFace](https://img.shields.io/badge/Server_AI-DeepFace-7C6CFF)
![Privacy](https://img.shields.io/badge/Browser_mode-images_stay_on_device-2ea44f)
![Responsive](https://img.shields.io/badge/Layout-mobile_%7C_tablet_%7C_desktop-8A2BE2)

</div>

---

## Overview

**FaceSense AI** is a face-analysis web app with two interchangeable engines behind one polished interface:

| | 🌐 Browser engine (default) | 🖥️ Server API engine (optional) |
| --- | --- | --- |
| Runs on | Your device, via TensorFlow.js (WebGL) | A FastAPI server you host |
| Setup | None. Open the page. | `pip install` and `uvicorn` |
| Privacy | Photos never leave the device | Photos are uploaded to your server |
| Detector | SSD MobileNet v1 | RetinaFace (also MTCNN, SSD, OpenCV Haar) |
| Embeddings | FaceNet-style 128-D descriptors | FaceNet512 (512-D) through DeepFace, configurable |
| Best for | Instant demos, mobile, static hosting | Higher accuracy and API integration |

Flip between them with one button in the top bar. If a server comparison fails, the app falls back to the browser
engine automatically.

---

## Features

- **Face detection** with bounding boxes, corner-bracket overlays and per-face confidence.
- **Multi-face support** with selectable face chips, so you can inspect each person in a group photo.
- **Emotion recognition** across seven expressions (happy, sad, angry, neutral, surprised, fearful, disgusted) with a
  probability bar for each.
- **Age estimation** on a visual age scale, shown with an explicit ±4 year uncertainty band.
- **Gender estimation** with a confidence value.
- **Face matching.** Load two portraits and the app encodes each into an embedding, computes cosine similarity and
  returns a verdict: **Same Person**, **Borderline** or **Different Person**, with an animated gauge, distance,
  threshold and model name.
- **Embedding visualiser.** In the match console, a compact barcode-style strip renders the 128-D descriptor of each loaded portrait.
- **Live pipeline view.** Six steps (decode, detection, expression net, age/gender net, embedding, report) light up in
  turn with millisecond timings.
- **Model status chips** that show each network loading and becoming ready.
- **Flexible input.** Drag and drop, click to browse, or paste straight from the clipboard. JPG, PNG and WEBP up to 10 MB.
- **Resilient by design.** Model weights load from a primary CDN with an automatic mirror fallback, and clear toast
  messages explain what went wrong.
- **Responsive UI** with breakpoints for desktop, tablet and phone, plus support for `prefers-reduced-motion`.

---

## Architecture

```text
                        ┌──────────────────────────────────────────────┐
                        │                  FRONTEND                    │
                        │   index.html · style.css · script.js         │
                        └───────────────┬──────────────────────────────┘
                                        │ mode switch
                 ┌──────────────────────┴───────────────────────┐
                 ▼                                              ▼
   ┌───────────────────────────┐                  ┌─────────────────────────────┐
   │   BROWSER ENGINE          │                  │   SERVER ENGINE             │
   │   face-api.js + TF.js     │                  │   FastAPI + DeepFace        │
   │   SSD MobileNet           │                  │   RetinaFace / MTCNN / SSD  │
   │   Expression CNN          │                  │   FER-2013 emotion CNN      │
   │   Age & gender CNN        │                  │   Age & gender CNNs         │
   │   128-D face descriptor   │                  │   FaceNet512 embeddings     │
   └───────────────────────────┘                  └─────────────────────────────┘
         no network after                              POST /analyze
         the models load                               POST /compare-faces
```

---

## Quick start

### 1. Run the frontend (no backend needed)

```bash
cd frontend
python3 -m http.server 8080
```

Open **http://localhost:8080**. To try it on your phone, open `http://<your-computer-ip>:8080` on the same Wi-Fi.

The `frontend` folder is fully static, so it can also be uploaded as-is to GitHub Pages, Netlify, Vercel or
Cloudflare Pages.

> The page needs an internet connection the first time to download the TensorFlow.js runtime and the model weights
> (about 13 MB in total) from a CDN.

### 2. Run the backend (optional, for the Server API engine)

```bash
cd backend
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- Interactive API docs (Swagger UI): **http://localhost:8000/docs**
- Health check: **http://localhost:8000/health**

The first request is slower because DeepFace downloads and loads model weights. Call `POST /warmup` once after
startup to pre-load everything.

Requirements: Python with TensorFlow 2.16 support (3.9 to 3.12 recommended) and a few GB of free disk space for the
dependencies and model weights.

### 3. Connect the two

Click **SERVER API** in the top bar. The app pings `/health` and switches engines if the server answers.

If your API runs on another host or port, pass it in the URL:

```text
http://localhost:8080/?api=http://192.168.1.20:8000
```

---

## API reference

Base URL: `http://localhost:8000`. All analysis endpoints accept `multipart/form-data` with an image file.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service status, detector, embedding model, threshold and version |
| `POST` | `/warmup` | Pre-load model weights so the first real request is fast |
| `POST` | `/detect-face` | Bounding boxes and confidence for every face |
| `POST` | `/analyze-emotion` | Dominant emotion plus all seven probabilities |
| `POST` | `/estimate-age` | Age estimate with an approximate range |
| `POST` | `/compare-faces` | Embedding cosine similarity between two images (`image1`, `image2`) |
| `POST` | `/analyze` | Full pipeline in one call: detection, emotion, age, gender and embeddings, with per-step timings |

### Example

```bash
curl -X POST http://localhost:8000/analyze \
  -F "image=@portrait.jpg"
```

```jsonc
{
  "faces_detected": 1,
  "emotion": "happy",
  "age": 29,
  "gender": "Woman",
  "confidence": 0.9731,
  "faces": [
    {
      "id": 1,
      "box": { "x": 212, "y": 96, "w": 180, "h": 224 },
      "confidence": 0.9987,
      "emotion": "happy",
      "emotion_confidence": 0.9731,
      "emotion_scores": { "happy": 0.9731, "neutral": 0.0204 /* … */ },
      "age": 29,
      "age_range": "25–33 yrs",
      "gender": "Woman",
      "gender_confidence": 0.9912,
      "embedding": [0.01532, -0.04218 /* … */]
    }
  ],
  "steps": [
    { "name": "decode", "ms": 6.2 },
    { "name": "detection", "ms": 241.8 },
    { "name": "attributes", "ms": 318.4 },
    { "name": "embedding", "ms": 276.9 }
  ],
  "processing_ms": 849.3
}
```

The values above only illustrate the response shape. Errors come back as standard HTTP errors with a `detail`
message: `400` (no face or undecodable image), `413` (file too large) and `415` (unsupported file type).

### Compare two faces

```bash
curl -X POST http://localhost:8000/compare-faces \
  -F "image1=@person_a.jpg" \
  -F "image2=@person_b.jpg"
```

Returns `similarity`, `similarity_percent`, `distance`, `threshold`, `result` (`"Same Person"` or
`"Different Person"`), the `model` used and `processing_ms`.

---

## Configuration

Backend settings live in `backend/config.py`:

| Setting | Default | Description |
| --- | --- | --- |
| `detector_backend` | `"retinaface"` | `retinaface`, `mtcnn`, `ssd` or `opencv` (Haar cascade, no extra downloads) |
| `embedding_model` | `"Facenet512"` | Any DeepFace embedding model, for example `Facenet`, `VGG-Face` or `ArcFace` |
| `cosine_threshold` | `0.30` | Similarity cut-off used for the "Same Person" verdict. Tune it for your data |
| `max_upload_mb` | `10` | Maximum upload size |
| `allowed_extensions` | `.jpg .jpeg .png .webp .bmp` | Accepted file types |
| `cors_origins` | `("*",)` | Allowed origins. **Restrict this in production** |

Frontend settings sit at the top of `frontend/script.js`: the model CDN list, the default `API_BASE`, the 10 MB limit,
the browser-engine similarity threshold (`COSINE_THRESHOLD`, default `0.55`) and the age uncertainty band.

---

## Models

**In the browser** (loaded through [`@vladmandic/face-api`](https://github.com/vladmandic/face-api) `1.7.13`):

| Task | Network | Size |
| --- | --- | --- |
| Face detection | SSD MobileNet v1 (minimum confidence 0.55) | ~5.4 MB |
| Landmarks (for embeddings) | 68-point landmark net | small |
| Expressions | FER-2013 CNN | ~0.9 MB |
| Age and gender | IMDB-WIKI CNN | ~0.4 MB |
| Embedding | FaceNet-style 128-D descriptor | ~6.2 MB |

**On the server** (through [DeepFace](https://github.com/serengil/deepface)): RetinaFace detection by default, FER-2013
emotion recognition, age and gender networks, and FaceNet512 embeddings. Detections below 0.5 confidence are dropped.

---

## Project structure

```text
FaceSense-AI/
├── frontend/
│   ├── index.html        # UI markup: hero, input stage, results panels, match console
│   ├── style.css         # Design system and responsive layout
│   └── script.js         # Engine switching, pipeline, overlays, charts, face matching
└── backend/
    ├── main.py           # FastAPI app and routes
    ├── config.py         # Central settings
    ├── requirements.txt
    ├── models/
    │   ├── detection.py  # Pluggable face detector (RetinaFace, MTCNN, SSD, Haar)
    │   ├── attributes.py # Emotion, age and gender via DeepFace, score normalisation
    │   └── recognition.py# Face embeddings and cosine verification
    └── utils/
        ├── imaging.py    # Upload validation and decoding
        └── schemas.py    # Pydantic response models (the API contract)
```

---

## Privacy & responsible use

Face analysis is sensitive. Please keep these points in mind:

- **Browser mode keeps images on your device.** Only the model files are downloaded. In **Server API** mode, images are
  sent to the server you configure. The reference backend processes uploads in memory and does not write them to disk.
- **Everything here is an estimate.** Age is typically off by several years, and expression recognition infers a
  visible expression, not a person's real feelings. Accuracy varies with lighting, pose, image quality and between
  demographic groups.
- **Face matching is a similarity score, not proof of identity.** The thresholds are tunable heuristics. Do not use
  this project for authentication, access control, hiring, law enforcement or any decision that affects people.
- **Get consent** before analysing photos of other people, and follow the biometric and privacy laws that apply to you
  (for example GDPR).

---

## Troubleshooting

| Symptom | Likely cause and fix |
| --- | --- |
| "RUNTIME OFFLINE" | The TensorFlow.js / face-api script could not load. Check your connection and that the CDN is reachable. |
| "MODELS UNAVAILABLE" | Neither model source answered. Check your network, or host the weights yourself and edit `MODEL_SOURCES`. |
| "Could not reach the API" | Make sure `uvicorn` is running, the port matches, and use `?api=http://host:port` if it is not on `localhost:8000`. |
| First server request is very slow | DeepFace is loading and downloading weights. Call `POST /warmup` once. |
| "No face detected" | Use a clearer, front-facing photo, or try another `detector_backend`. |
| Browser CORS error | Add your frontend's origin to `cors_origins` in `backend/config.py`. |

---

## Roadmap ideas

- [ ] Live webcam analysis
- [ ] Face-landmark overlay and head-pose estimation
- [ ] Batch analysis and CSV/JSON export of reports
- [ ] Docker image for the backend
- [ ] Persian and other language UI
- [ ] Self-hosted model weights for fully offline use
- [ ] Automated tests for the API

---

## Credits

- Concept and design: **Mohammadreza Asadpour**
- In-browser inference: [face-api.js](https://github.com/vladmandic/face-api) (vladmandic fork) on [TensorFlow.js](https://www.tensorflow.org/js)
- Server-side face analysis: [DeepFace](https://github.com/serengil/deepface) by Sefik Ilkin Serengil
- API framework: [FastAPI](https://fastapi.tiangolo.com/)

<div align="center">

**See what the model sees, and decide for yourself how much to trust it.** 👁️

</div>
