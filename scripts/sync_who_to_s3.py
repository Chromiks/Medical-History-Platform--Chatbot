import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import requests
from botocore.exceptions import ClientError
from dotenv import load_dotenv

# Add project root to sys.path so we can import init_db, save_url
sys.path.append(str(Path(__file__).resolve().parent.parent))
from data.metadata.db_utils import init_db, save_url

# Load environment variables from `.env`
load_dotenv()

# Configuration via environment variables
S3_BUCKET = os.getenv("WHO_S3_BUCKET")
AWS_REGION = os.getenv("AWS_REGION", "eu-north-1")
AWS_ACCESS_KEY_ID = os.getenv("WHO_S3_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("WHO_S3_SECRET_ACCESS_KEY")

BASE_DIR = Path(__file__).resolve().parent


def upload_to_s3(url, bucket, s3_client, max_retries=3, delay=5):
	"""
	Downloads a file from `url` if missing in S3 bucket, then uploads it.
	"""
	key = url.split("/")[-1]
	# Check existence
	try:
		s3_client.head_object(Bucket=bucket, Key=key)
		save_url(key, url)
		print(f"✅ Already in S3: s3://{bucket}/{key}")
		return
	except ClientError as e:
		if e.response['Error']['Code'] != '404':
			print(f"Error checking {key} in S3: {e}")
			return
	# Download locally
	for attempt in range(1, max_retries + 1):
		try:
			print(f"📥 Downloading {url} (attempt {attempt})")
			resp = requests.get(url, stream=True)
			resp.raise_for_status()
			data = resp.content
			break
		except Exception as e:
			print(f"Download error: {e}")
			if attempt < max_retries:
				time.sleep(delay)
			else:
				return
	# Upload to S3
	try:
		print(f"☁️ Uploading to S3: {key}")
		s3_client.put_object(Bucket=bucket, Key=key, Body=data)
		save_url(key, url)
	except Exception as e:
		print(f"Upload error: {e}")


def main():
	init_db()
	if not S3_BUCKET:
		print("Please set WHO_S3_BUCKET environment variable.")
		sys.exit(1)

	# List of WHO PDF URLs
	who_pdf_urls = [
		"https://apps.who.int/iris/bitstream/handle/10665/344424/9789240033986-eng.pdf",
		# add more as needed
	]

	s3 = boto3.client(
		's3',
		region_name=AWS_REGION,
		aws_access_key_id=AWS_ACCESS_KEY_ID,
		aws_secret_access_key=AWS_SECRET_ACCESS_KEY)
	# Ensure bucket exists
	try:
		s3.head_bucket(Bucket=S3_BUCKET)
	except ClientError:
		print(f"Bucket {S3_BUCKET} does not exist or is not accessible.")
		sys.exit(1)

	with ThreadPoolExecutor(max_workers=1) as pool:
		pool.map(lambda url: upload_to_s3(url, S3_BUCKET, s3), who_pdf_urls)
	print("✅ Sync to S3 complete.")


if __name__ == '__main__':
	main()
