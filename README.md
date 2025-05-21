# Project Title

A brief description of your project.

## Features

- Streamlit web app
- Embedding with Sentence Transformers
- OpenAI-compatible chat interface
- PDF downloading and processing

## Setup

### 1. Clone the repository

```sh
git clone https://github.com/yourusername/your-repo.git
cd your-repo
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

MIT License (or your chosen license)
