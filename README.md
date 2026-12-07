# CortexAI — Multi-Modal RAG & Agentic AI Workspace

CortexAI is a lightweight, full-stack AI workspace combining TF-IDF semantic document retrieval, automated tabular ML profiling, Chart.js visualizations, and hybrid LLM / local NLP synthesis inside a responsive Glassmorphism UI.

> **Live Demo:** [https://cortexai.onrender.com](https://cortexai-3332.onrender.com/)

## Key Features

- **Semantic Document RAG (`DocumentRAGEngine`)**: Extracts text page-by-page from `.pdf`, `.txt`, and `.md` files, splits content into overlapping chunks (~450 characters, 80-character overlap), fits a `TfidfVectorizer(ngram_range=(1, 2), stop_words='english', sublinear_tf=True)` matrix, and ranks passages via cosine similarity with page citations and `0–100%` confidence scores.
- **Automated Tabular ML Profiling (`TabularMLEngine`)**: Analyzes `.csv` datasets with `pandas` and `numpy` to compute row/column dimensions, missing value statistics, numeric summary metrics (`mean`, `min`, `max`, `std`, `median`), top feature correlations, and up to two interactive Chart.js datasets (categorical bar distribution and numeric trend line).
- **4 Specialized Agent Modes**: Switch seamlessly between `General Assistant`, `Document RAG`, `Data Analyst`, and `Code Architect`.
- **Hybrid LLM + Local NLP Fallback**: Uses `GEMINI_API_KEY` or `GROQ_API_KEY` (from `.env` or browser settings) when configured, and runs a fast local NLP extractive synthesis fallback out-of-the-box with zero paid API keys or heavy PyTorch downloads.
- **Glassmorphism AI Studio UI**: Obsidian dark and frost light themes, `localStorage` chat session persistence, collapsible source citation drawers, response latency telemetry, Markdown + `highlight.js` code copy blocks, and Web Speech API voice input/output.

## Tech Stack

- **Backend**: Python, Flask, Gunicorn, `python-dotenv`, `requests`
- **AI / ML & Data**: `scikit-learn`, `numpy`, `pandas`, `pypdf`
- **Frontend**: Vanilla JavaScript (ES6+), CSS3 Glassmorphism, `marked.js`, `highlight.js`, `Chart.js`, Web Speech API

## Project Structure

```text
CortexAI/
├── app.py                  # Flask REST API & hybrid LLM/local-NLP router
├── ml_engine.py            # DocumentRAGEngine & TabularMLEngine pipelines
├── requirements.txt        # Lightweight Render-friendly dependencies
├── .gitignore              # Environment, cache, and temp upload exclusions
├── README.md               # Project documentation
├── templates/
│   └── index.html          # Glassmorphism AI Studio workspace template
└── static/
    ├── css/
    │   └── style.css       # Obsidian dark & frost light Glassmorphism styles
    └── js/
        └── app.js          # Sessions, uploads, Chart.js, Markdown, & voice logic
```

## Local Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/RootSyntax-Dev/CortexAI.git
   cd CortexAI
   ```

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure optional environment variables**

   Create a `.env` file in the project root if you want server-side LLM keys (optional; the app runs locally without keys via NLP synthesis):

   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   FLASK_SECRET_KEY=your_session_secret
   ```

5. **Run the development server**

   ```bash
   python app.py
   ```

   Open `http://localhost:5000` in your browser.

## Render Deployment

CortexAI is pre-configured for low-memory cloud hosting on Render:

- **Build Command**: `pip install -r requirements.txt`
- **Start Command**: `gunicorn app:app`
- **Environment Variables** (optional): `GEMINI_API_KEY`, `GROQ_API_KEY`, `FLASK_SECRET_KEY`

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Renders the CortexAI Glassmorphism Studio UI (`templates/index.html`) |
| `GET` | `/api/health` | Returns service health status (`{"status": "ok", "service": "CortexAI"}`) |
| `POST` | `/api/upload` | Uploads and indexes `.pdf`, `.txt`, `.md`, or `.csv` files (up to 10 MB) |
| `GET` | `/api/documents` | Lists active session knowledge base documents, chunk counts, and CSV profiles |
| `DELETE` | `/api/documents/<doc_id>` | Removes a document or dataset from the active session knowledge base |
| `POST` | `/api/chat` | Processes multi-mode chat with RAG citations, CSV ML insights, LLM calls, or local NLP synthesis |

---

<p align="center">Developed with ❤️ by <strong>RootSyntax-Dev</strong></p>
