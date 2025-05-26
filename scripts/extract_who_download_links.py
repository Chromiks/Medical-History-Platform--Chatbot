import argparse
import csv
import sys


def main():
	parser = argparse.ArgumentParser(
		description="Extract WHO PDF download links from a metadata CSV"
	)
	parser.add_argument(
		"input_csv",
		help="Path to the input CSV (comma-delimited) file"
	)
	parser.add_argument(
		"output_txt",
		help="Path to write the extracted download URLs (.txt, one per line)"
	)
	args = parser.parse_args()

	links = []
	with open(args.input_csv, newline="", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		for row in reader:
			isbn_field = row.get("dc.identifier.isbn", "").strip()
			uri_field = row.get("dc.identifier.uri", "").strip()

			# 1) Must have a URI
			if not uri_field or "/handle/" not in uri_field:
				continue

			# 2) Must have at least 13 chars in the ISBN field
			if len(isbn_field) < 13:
				continue

			# Extract the first 13 chars as the ISBN
			isbn = isbn_field[:13]

			# Build the bitstream download URL
			bitstream_base = uri_field.replace(
				"/handle/", "/bitstream/handle/"
			).rstrip("/")
			download_url = f"{bitstream_base}/{isbn}-eng.pdf"

			links.append(download_url)

	if not links:
		print("⚠️  No valid download links found.", file=sys.stderr)
		sys.exit(1)

	# Write out
	with open(args.output_txt, "w", encoding="utf-8") as out:
		for url in links:
			out.write(url + "\n")

	print(f"✅ Extracted {len(links)} links to {args.output_txt}")


if __name__ == "__main__":
	main()
