# AI-Powered Medical History Platform

A Retrieval-Augmented Generation (RAG) chatbot that answers personalized medical-history questions by grounding an LLM in WHO clinical guidelines. Built as a proof-of-concept under Microsoft's Bachelor Sponsorship Program, mentored by two Microsoft engineers.

## Features

- Streamlit web app
- Embedding with Sentence Transformers
- OpenAI-compatible chat interface
- PDF downloading and processing

## Setup

### 1. Clone the repository

```sh
git clone https://github.com/AlySerry0/Medical-History-Platform---Chatbot.git
cd Medical-History-Platform---Chatbot
```

### 2. Create a virtual environment

```sh
python -m venv .venv
source .venv/Scripts/activate  # On Windows
# or
source .venv/bin/activate      # On Linux/Mac
```

### 3. Install dependencies

#### For CPU (default, suitable for Streamlit Cloud and most Linux servers):

```sh
pip install --upgrade pip
pip install -r requirements.txt
```

#### For local development with CUDA (NVIDIA GPU):

```sh
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the root directory:

```
GITHUB_API_KEY=your_api_key_here
```

## Usage

### Run the Streamlit app

```sh
streamlit run app.py
```

### Download WHO PDFs

```sh
python scripts/downloadWHO.py
```

## Deployment

- For Streamlit Cloud or other Linux/CPU environments, use the default `requirements.txt`.
- Do not include CUDA or Windows-specific wheels in `requirements.txt`.

## License

MIT License
