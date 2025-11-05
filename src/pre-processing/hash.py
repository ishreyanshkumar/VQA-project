import pandas as pd
import requests
import hashlib
import sys
import concurrent.futures
import os
from tqdm import tqdm # Import tqdm for a progress bar

# --- CONFIGURATION ---
# Default input/output names. Can be changed via command-line arguments.
DEFAULT_INPUT_FILENAME = 'dataset.csv'
DEFAULT_OUTPUT_FILENAME = 'verified_images.csv'
# Number of parallel downloads.
# 32 is a good start. Increase this (e.g., to 50) if your network is fast.
MAX_WORKERS = 32
# --- END CONFIGURATION ---


# --- Status Constants ---
# We use these to report the result of each row verification
MATCH = "MATCH"
MISMATCH = "MISMATCH"
FAIL = "FAIL"
# ------------------------


def get_sha256_hash(data_bytes):
    """Calculates the SHA-256 hash of the given bytes and returns the hex digest."""
    sha256 = hashlib.sha256()
    sha256.update(data_bytes)
    return sha256.hexdigest()

def verify_single_image(row_tuple):
    """
    Downloads and verifies a single image.
    Designed to be run in a thread pool.
    Takes a tuple (index, row_data)
    Returns a tuple of (STATUS, row_data)
    """
    index, row = row_tuple
    url = row.get('image_url')
    expected_hash = str(row.get('image_sha256', '')).strip()

    if not url or pd.isna(url) or not expected_hash:
        return (FAIL, row) # Return FAIL status if URL or hash is missing

    try:
        # Download the image with a timeout
        response = requests.get(url, timeout=10)
        
        # Check for bad HTTP status codes (e.g., 404 Not Found)
        response.raise_for_status() 
        
        image_bytes = response.content
        calculated_hash = get_sha256_hash(image_bytes)
        
        if calculated_hash == expected_hash:
            return (MATCH, row) # Return MATCH status and the row
        else:
            return (MISMATCH, row) # Return MISMATCH status and the row

    except requests.exceptions.RequestException:
        pass # Will be caught by the final return
    except Exception:
        pass # Will be caught by the final return
        
    return (FAIL, row) # Any exception or failure leads to FAIL

def main(input_file, output_file):
    """
    Main function to read CSV, process images in parallel, and save results.
    """
    
    # --- 1. Read Input CSV ---
    try:
        df = pd.read_csv(input_file)
        if 'image_url' not in df.columns or 'image_sha256' not in df.columns:
            print(f"Error: Input file '{input_file}' must contain 'image_url' and 'image_sha256' columns.", file=sys.stderr)
            return
    except FileNotFoundError:
        print(f"Error: Input file '{input_file}' not found.", file=sys.stderr)
        return
    except Exception as e:
        print(f"Error reading CSV: {e}", file=sys.stderr)
        return

    total_rows = len(df)
    if total_rows == 0:
        print("Input file is empty. Exiting.")
        return
        
    print(f"Successfully loaded {total_rows} rows. Starting verification with {MAX_WORKERS} parallel workers...")

    matched_rows = []
    mismatched_rows = []
    failed_rows = []
    
    # --- 2. Process in Parallel using ThreadPoolExecutor ---
    tasks = list(df.iterrows())
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Use tqdm to create a progress bar
        results = list(tqdm(executor.map(verify_single_image, tasks), total=total_rows, desc="Verifying Images"))
        
    # --- 3. Collect Results ---
    for (status, row) in results:
        if status == MATCH:
            matched_rows.append(row)
        elif status == MISMATCH:
            mismatched_rows.append(row)
        elif status == FAIL:
            failed_rows.append(row)
            
    matched_count = len(matched_rows)
    mismatched_count = len(mismatched_rows)
    failed_count = len(failed_rows)

    # --- 4. Save Matched Rows to New CSV (ONE single write operation) ---
    print("\nProcessing complete.")
    if matched_rows:
        matched_df = pd.DataFrame(matched_rows)
        # Ensure the column order matches the original file
        matched_df = matched_df[df.columns]
        
        matched_df.to_csv(output_file, index=False)
        print(f"\nSaved {matched_count} matching rows to '{output_file}'.")
    else:
        print(f"\nNo rows had matching hashes. Output file '{output_file}' was not created.")

    # --- 5. Print Statistics ---
    print("\n" + "---" * 10)
    print("  Verification Summary")
    print("---" * 10)
    print(f"Total rows processed: {total_rows}")
    print(f"  > Matches (hash OK):     {matched_count}")
    print(f"  > Mismatches (wrong hash): {mismatched_count}")
    print(f"  > Failed (download/empty): {failed_count}")
    
    # Calculate percentages
    if total_rows > 0:
        percent_mismatch = (mismatched_count / total_rows) * 100
        percent_failed = (failed_count / total_rows) * 100
        percent_matched = (matched_count / total_rows) * 100
        
        print("\n" + "---" * 10)
        print("  Percentages")
        print("---" * 10)
        print(f"  > Matched:     {percent_matched:6.2f}%")
        print(f"  > Wrong Hash:  {percent_mismatch:6.2f}%")
        print(f"  > Failed:      {percent_failed:6.2f}%")
    print("---" * 10)

# --- Main execution ---
if __name__ == "__main__":
    # Allow overriding default filenames via command-line arguments
    input_arg = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT_FILENAME
    output_arg = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT_FILENAME
    
    main(input_arg, output_arg)