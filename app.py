import os
# __import__('pysqlite3')
import subprocess
import sys
import types

import streamlit as st
from filelock import FileLock, Timeout

# sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

INIT_FLAG = "init_done.flag"
LOCK_FILE = "init.lock"


def run_once_on_startup():
	lock = FileLock(LOCK_FILE)
	try:
		# only one process can grab this lock at a time
		with lock.acquire(timeout=1):
			if not os.path.exists(INIT_FLAG):
				print("🔄 Running one-time initialization…")
				# run as modules so imports work
				print("Initializing the database and downloading WHO guidelines...")
				subprocess.run([sys.executable, "scripts/sync_who_to_s3.py"], check=True)
				subprocess.run([sys.executable, "scripts/download_who_from_s3.py"], check=True)
				subprocess.run([sys.executable, "scripts/index_who_guidelines.py"], check=True)
				subprocess.run([sys.executable, "scripts/index_data.py"], check=True)
				# any other one-time tasks...
				# mark it done
				open(INIT_FLAG, "w").close()
			else:
				print("✅ Initialization already done, skipping.")

	except Timeout:
		# another process is doing the init; just move on
		pass


# call it exactly once at import time
run_once_on_startup()

# Patch torch.classes to avoid Streamlit inspection errors
sys.modules["torch.classes"] = types.ModuleType("torch.classes")

from model_loader.load_models import load_all_models

from llm.sentiment.config import id2label
from reasoning.lime_analysis import explain_with_lime_and_llm
from reasoning.response_generation import generate_explainable_response

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from retriever.vector_store import retrieve_relevant
from llm.prompt_engineering import augment_prompt, classify_query_type, extract_sentiment
from llm.openai_chat import generate_chat_response

emotion_tokenizer, emotion_classifier, lime_model, lime_tokenizer, explainable_response_model, explainable_response_tokenizer = load_all_models()
# Streamlit UI setup
st.set_page_config(page_title="Medical Assistant Chatbot", layout="centered")
st.title("🩺 Medical Assistant Chatbot")
st.write("Ask questions based on your medical history and external medical knowledge.")

# Session state for chat history
if "user_query_history" not in st.session_state:
	st.session_state.user_query_history = []

if "chat_history" not in st.session_state:
	st.session_state.chat_history = []

if "response_history" not in st.session_state:
	st.session_state.response_history = []

if "user_query_final" not in st.session_state:
	st.session_state.user_query_final = ""

# User selection (simulate multiple patients)
user_id = st.selectbox("Select Patient Profile", ["user_001", "user_002", "user_003"])


def submit_query():
	"""Submit the query and process it."""
	if "temp_user_query" in st.session_state and st.session_state.temp_user_query:
		st.session_state.user_query_final = st.session_state.temp_user_query
		st.session_state.temp_user_query = ""
		st.session_state.user_query_history.append(st.session_state.user_query_final)


# Input field for user query
query_submitted = st.text_input(
	"What would you like to ask?",
	placeholder="e.g., Why is my sugar still high?",
	key="temp_user_query",
	label_visibility="visible",
	on_change=submit_query,
)

# Clear history button
if st.button("Reset Conversation"):
	st.session_state.chat_history = []
	st.session_state.response_history = []
	st.session_state.user_query_history = []
	st.session_state.user_query_final = ""
	st.rerun()

if "reasoning_active" not in st.session_state:
	st.session_state.reasoning_active = False

# Display toggle button with dynamic label
button_label = "Reasoning: ✅" if st.session_state.reasoning_active else "Reasoning: ❌"
if st.button(button_label):
	st.session_state.reasoning_active = not st.session_state.reasoning_active
	st.rerun()

# Process the final user query
if st.session_state.user_query_final:
	current_query = st.session_state.user_query_final

	# Step 1: Analyze user intent
	query_type = classify_query_type(current_query)
	sentiment = extract_sentiment(st.session_state.user_query_history)
	print(sentiment["label"], sentiment["score"], sentiment["empathy"], sentiment["current_sentiment"])
	reasoning = st.session_state.reasoning_active

	# Step 2: Retrieve context (internal + external)
	internal_docs = retrieve_relevant(current_query, namespace=user_id, k=3)
	external_docs = retrieve_relevant(current_query, "external_who_guidelines", k=5)
	full_context = internal_docs + external_docs
	lime_explanation = ""
	technical = True
	if reasoning:
		lime_explanation = explain_with_lime_and_llm(current_query, emotion_classifier,
		                                        [id2label[i] for i in range(len(id2label))],id2label,lime_model,lime_tokenizer)

	# Step 3: Construct prompt for GPT-4
	final_prompt = augment_prompt(current_query, full_context, sentiment["label"], sentiment["score"],
	                              sentiment["empathy"], query_type, reasoning)
	# print(final_prompt)
	# Step 4: Generate response using history
	with st.spinner("Generating response..."):
		response = generate_chat_response(final_prompt, chat_history=st.session_state.chat_history)
		explainable_response = ""
		if reasoning:
			explainable_response = generate_explainable_response(sentiment["label"], sentiment["score"],
			                                                     sentiment["empathy"], sentiment["current_sentiment"],
			                                                     current_query,
			                                                     external_docs, internal_docs, lime_explanation,
			                                                     technical, explainable_response_model,
			                                                     explainable_response_tokenizer)

	# Save interaction
	st.session_state.chat_history.append({"role": "user", "content": final_prompt})
	st.session_state.chat_history.append({"role": "assistant", "content": response})
	st.session_state.response_history.append((current_query, response, explainable_response, full_context))

	# Clear the final query to avoid reprocessing
	st.session_state.user_query_final = ""
	# Clear the input field
	st.session_state.user_query = ""
	st.rerun()

# Display conversation history
if st.session_state.response_history:
	st.subheader("💬 Chat History")
	for i, (question, answer, explanation, context) in enumerate(reversed(st.session_state.response_history)):
		with st.container():
			st.markdown(
				f"<div style='background-color:#1f2937; color:#ffffff; padding:14px 12px; border-radius:10px; margin-bottom:8px;'><strong>User:</strong> {question}</div>",
				unsafe_allow_html=True
			)
			st.markdown(
				f"<div style='background-color:#2d3748; color:#d1fae5; padding:14px 12px; border-radius:10px; margin-top:6px; margin-bottom:6px;'><strong>Assistant:</strong> {answer}</div>",
				unsafe_allow_html=True
			)
			st.markdown(
				f"<div style='background-color:#374151; color:#fbbf24; padding:14px 12px; border-radius:10px; margin-top:6px; margin-bottom:8px;'><strong>Explanation:</strong> {explanation}</div>",
				unsafe_allow_html=True
			)
			with st.expander("Context Used", expanded=False):
				for doc in context:
					st.markdown(f"- {doc}")
			st.markdown("---")
