import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()

# Configuration
# Configuration via environment variables
S3_BUCKET = os.getenv("WHO_S3_BUCKET")
AWS_REGION = os.getenv("AWS_REGION", "eu-north-1")
AWS_ACCESS_KEY_ID = os.getenv("WHO_S3_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("WHO_S3_SECRET_ACCESS_KEY")

BASE_DIR = Path(__file__).resolve().parent
SAVE_DIR = BASE_DIR.parent / "data" / "who"


def download_object(key, bucket, download_dir, s3_client):
	dest = download_dir / key
	if dest.exists():
		print(f"✅ Already downloaded: {dest}")
		return
	os.makedirs(dest.parent, exist_ok=True)
	try:
		print(f"📥 Downloading s3://{bucket}/{key} → {dest}")
		s3_client.download_file(bucket, key, str(dest))
	except ClientError as e:
		print(f"Error downloading {key}: {e}")


def main():
	if not S3_BUCKET:
		print("Please set WHO_S3_BUCKET environment variable.")
		sys.exit(1)

	s3 = boto3.client(
		's3',
		region_name=AWS_REGION,
		aws_access_key_id=AWS_ACCESS_KEY_ID,
		aws_secret_access_key=AWS_SECRET_ACCESS_KEY)
	# List objects in bucket
	paginator = s3.get_paginator('list_objects_v2')
	pages = paginator.paginate(Bucket=S3_BUCKET)

	keys = []
	for page in pages:
		for obj in page.get('Contents', []):
			keys.append(obj['Key'])

	if not keys:
		print(f"No objects found in bucket {S3_BUCKET}.")
		return

	with ThreadPoolExecutor(max_workers=4) as pool:
		pool.map(lambda key: download_object(key, S3_BUCKET, SAVE_DIR, s3), keys)
	print("✅ Download from S3 complete.")


if __name__ == '__main__':
	main()
