import os
import requests
from concurrent.futures import ThreadPoolExecutor


def download_pdf(url, save_dir):
	filename = os.path.join(save_dir, url.split("/")[-1])
	basename = os.path.basename(filename)
	if os.path.exists(filename):
		print(f"✅ Already downloaded: {filename}")
		return
	print(f"📥 Downloading {url} → {filename}")
	response = requests.get(url)
	with open(filename, "wb") as f:
		f.write(response.content)
	URL_MAP[basename] = url


def download_pdfs(pdf_urls, save_dir="../data/who"):
	os.makedirs(save_dir, exist_ok=True)
	with ThreadPoolExecutor() as executor:
		executor.map(lambda url: download_pdf(url, save_dir), pdf_urls)
	print("✅ All PDFs processed!")


if __name__ == "__main__":
	URL_MAP = {}
	who_pdf_urls = [
		"https://apps.who.int/iris/bitstream/handle/10665/344424/9789240033986-eng.pdf",  # Hypertension
	]
	download_pdfs(who_pdf_urls)