import argparse
import os
import numpy as np

from src.util.data_loading import load_item_data

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--items-file', default="item_information_clean.csv")
    args = parser.parse_args()

    items_path = os.path.join(args.data_path, args.items_file)
    items_df = load_item_data(items_path)

    text_col = 'item_id_aciklama' if 'item_id_aciklama' in items_df.columns else items_df.columns[-1]
    texts = items_df[text_col].fillna("").astype(str).tolist()

    print(f"Found {len(texts)} item descriptions. Loading tokenizer.")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("BAAI/bge-m3")

    print("Tokenizing")
    lengths = [len(tokenizer.encode(t)) for t in texts]
    lengths = np.array(lengths)

    print("\n TOKEN LENGTH DISTRIBUTION ")
    print(f"    mean     : {lengths.mean():.2f}")
    print(f"    median   : {np.median(lengths):.2f}")
    print(f"    90th pct : {np.percentile(lengths, 90):.2f}")
    print(f"    95th pct : {np.percentile(lengths, 95):.2f}")
    print(f"    99th pct : {np.percentile(lengths, 99):.2f}")
    print(f"    max      : {lengths.max()}")
    print()
    for cutoff in [128, 256, 512, 1024]:
        pct = (lengths > cutoff).mean() * 100
        print(f" share of descriptions exceeding {cutoff} tokens: %{pct:.2f}")

if __name__ == '__main__':
    main()
