import os
import sys

# Ensure current directory is in path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from lars.lars_model import generate_lars_dataset_csv

# Ensure the 'data' directory exists
os.makedirs("data", exist_ok=True)

# Generate 30k LARS samples as requested
print("[*] Generating 30,000 LARS samples...")
dataset = generate_lars_dataset_csv(output_path="data/lars_dataset.csv", sample_count=30000)
print(f"[*] Success! Saved to 'data/lars_dataset.csv'. Size: {len(dataset)}")
