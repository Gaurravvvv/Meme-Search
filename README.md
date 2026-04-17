<div align="center">
    <h1>🚀 Next-Gen Multimodal Meme Search Engine 🧠</h1>
    <i>Find the perfect meme for every situation using Live Web Scraping & Artificial General Intelligence (CLIP)</i>
</div>

## 📖 Overview
The **Meme Search Engine** is a cutting-edge, modernized web application designed to semantically match your text descriptions (the "situations") with the perfect graphical meme templates. 

Originally built as an offline database search tool relying upon static GloVe linguistic dictionaries, the project has evolved into a fully dynamic **Artificial Neural Network (ANN)** powerhouse. It no longer just scans an outdated local dictionary! When you query a situation, the backend spiders the live internet, extracts relevant pictures, processes them through OpenAI's powerful Multimodal AI (`CLIP`), and utilizes matrix-level similarity math to definitively calculate which image relates best to your joke.

## ✨ Features
1. **Live Semantic Text-to-Image Ranking**: Describe a scenario (e.g., *"programmer crying over bug"*), and the engine will natively rank and retrieve the most semantically relevant graphical matches.
2. **Native Web-Scraping**: Integrates `BeautifulSoup4` to dive directly into live internet platforms (ImgFlip) to rip candidate templates directly matching your conceptual idea. 
3. **OpenAI CLIP Engine**: Uses HuggingFace's `sentence-transformers` library to seamlessly map the semantic neural layout of your text query onto the raw pixel geometry of fetched internet memes!
4. **Responsive Frontend**: Clean and snappy web interface built on Flask and JS for live autocomplete and grid navigation.

---

## 🛠️ How It Works (The Architecture)

This application is composed of two primary engines: a **Flask UI Service** handling the frontend presentation, and a **FastAPI backend** running the heavy computational AI components.

### 1. The Frontend (Flask/Waitress)
Located internally under the `frontend/` directory, this server strictly manages rendering visuals.
*   **Routing**: Sends index, autocomplete, and meme page rendering queries asynchronously without blocking user traffic.
*   **Protection Built-In**: Implements graceful timeouts and dynamic exception wrappers to ensure the portal stays live even if the massive AI backend is momentarily down or unresponsive!
*   **Production Handled**: Runs locally on a high-availability `waitress` server rather than the weak default Flask WSGI daemon.

### 2. The Backend / AI Core (FastAPI)
Located securely under `api/`, the core engine spins up `uvicorn` and coordinates live AI inference.
*   **Live Web Fetcher**: Incoming search requests bypass our old offline models and jump straight onto the web. It constructs native internet requests out to database networks like Imgflip, cleanly scraping raw `.jpg` template assets.
*   **Multimodal Inference**: Raw internet data pours back into the server. We natively invoke **OpenAI's `clip-ViT-B-32`** Neural Network. Instead of using simple word matching, the model translates your English Search prompt into a giant cluster of thousands of numbers (An Array Embedding). Simultaneously, it looks at the actual *pixel groupings / geometry* of the downloaded internet memes and constructs a second Array Embedding for each picture!
*   **Cosine Similarity Matching**: By executing a mathematical dot product (Cosine Similarity) overlaying the Image Arrays against the Sentence Array, the engine immediately isolates exactly which picture structurally and contextually relates strongest to your textual situation!
*   **Result Dispatch**: The sorted, highest mathematically scored visual arrays are immediately dumped securely back into JSON and routed aggressively to the Frontend to display onto your screen.

---

## 📂 Project Structure Walkthrough

| File/Directory | Purpose |
| --- | --- |
| `frontend/app.py` | The absolute core of your Web UI. Defines the routes, sets up graceful connection pooling with the `requests` library, and serves html documents. |
| `frontend/wsgi.py` | The main initializer for the Waitress production serving engine. Wrap script to host `frontend/app.py` securely on port 5006. |
| `frontend/static/` & `templates/` | Core CSS, JavaScript, and Jinja2-infused HTML markup ensuring the interface looks stunning. |
| `api/app.py` | The supreme FastAPI router. Instantiates lifecycle contexts preventing startup depreciation warnings, establishes internet fetching logic, and builds vectorization arrays. |
| `api/sentence_vectorizer.py` | The Artificial Neural Network wrapper. Hardcoded wrapper deploying `sentence-transformers` allowing us to natively load and inference OpenAI's **CLIP** models into your RAM. |
| `api/image_extractor.py` | Houses legacy fallback operations, historically tracking local image arrays using legacy deep-vision frameworks (ResNet18). |
| `api/config.py` | Absolute path mapping configurations locking static endpoints tight regardless of where you execute your commands from locally. |
| `requirements.txt` | Fully consolidated library index. Merged dependencies across both UI and AI, including modern setups like `fastapi`, `flask-caching`, `waitress`, and `torch`. |

---

## ⚡ Setup & Usage Configuration

The system is fully portable and compatible across modern Python 3.10 to 3.13 versions!

### 1. Initialize Your Workplace Environment 
Open a dedicated terminal anywhere inside the root configuration folder. Ensure you are cleanly partitioned.
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Boot Up The Services
Since this relies on microservices decoupling the UI from the AI computations, you must trigger them separately using two separate console windows!

**Terminal 1 (The Artificial Neural Network API):**
*   **Command**: `python api/app.py`
*   *Note: During your very FIRST run handling a live search request, the server might hang for 15-30 seconds organically! This happens seamlessly under the hood as HuggingFace safely extracts OpenAI's 300MB CLIP weights to your local hardware's memory buffer!*

**Terminal 2 (The Visual Frontend):**
*   **Command**: `python frontend/wsgi.py`

### 3. Open the App!
Navigate natively to `http://localhost:5006/` on any desktop or mobile browser. 
Type your situation (e.g. "*programmer crying*") directly into the search bar, click Search, and watch the A.I. spider the internet to match your exact humor!
