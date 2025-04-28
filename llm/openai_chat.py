from dotenv import load_dotenv

load_dotenv()
from openai import OpenAI
import os

endpoint = "https://models.github.ai/inference"
client = OpenAI(base_url=endpoint, api_key=os.getenv("GITHUB_API_KEY"))

def generate_chat_response(prompt, chat_history=None, model="openai/gpt-4o-mini", temperature=0.3):
    try:
        messages = [
            {"role": "system", "content": "You are a knowledgeable and empathetic medical assistant."}
        ]

        # Add previous chat history if available
        if chat_history:
            messages.extend(chat_history)

        # Append the current user query
        messages.append({"role": "user", "content": prompt})

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"❌ OpenAI API error: {str(e)}"