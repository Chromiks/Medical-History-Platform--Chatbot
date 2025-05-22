import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = BASE_DIR.parent / "data" / "who"

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from data.metadata.db_utils import init_db, save_url

import time
from requests.exceptions import RequestException


def download_pdf(url, save_dir, max_retries=10, delay=5):
	filename = os.path.join(save_dir, url.split("/")[-1])
	basename = os.path.basename(filename)
	if os.path.exists(filename):
		print(f"✅ Already downloaded: {filename}")
		return
	for attempt in range(max_retries):
		try:
			print(f"📥 Downloading {url} → {filename} (Attempt {attempt + 1})")
			response = requests.get(url)
			if response.status_code == 429:
				print("⚠️ Rate limited. Waiting before retry...")
				time.sleep(delay)
				continue
			response.raise_for_status()
			with open(filename, "wb") as f:
				f.write(response.content)
			save_url(basename, url)
			break
		except RequestException as e:
			print(f"❌ Error: {e}")
			time.sleep(delay)


def download_pdfs(pdf_urls, save_dir=SAVE_DIR, max_workers=2):
	os.makedirs(save_dir, exist_ok=True)
	with ThreadPoolExecutor(max_workers=max_workers) as executor:
		executor.map(lambda url: download_pdf(url, save_dir), pdf_urls)
	print("✅ All PDFs processed!")


if __name__ == "__main__":
	init_db()
	who_pdf_urls = [
		"https://apps.who.int/iris/bitstream/handle/10665/344424/9789240033986-eng.pdf",
	]
	download_pdfs(who_pdf_urls)
