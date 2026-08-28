import argparse
import os

from src.util.data_loading import load_user_event_data
from src.util.evaluation import leave_last_item_out_split

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--events-file', default='user_event_data_clean.csv')
    parser.add_argument('--item-col', default='item_id')
    parser.add_argument('--user-col', default='client_id')
    args = parser.parse_args()

    events_path = os.path.join(args.data_path, args.events_file)
    print(f'Loading data: {events_path}')
    df = load_user_event_data(events_path)

    total_users = df[args.user_col].nunique()
    train_df, test_df = leave_last_item_out_split(df, user_col=args.user_col, item_col=args.item_col)

    print(f"\nSPLIT")
    print(f"train rows {len(train_df)}")
    print(f"test rows {len(test_df)}")

    train_users = set(train_df[args.user_col].unique())
    test_users = set(test_df[args.user_col].unique())
    print(f"users present in test: {len(test_users)} (%{len(test_users)/total_users*100:.2f})")
    print(f"users remaining only in train: {total_users - len(test_users)} (%{(total_users - len(test_users))/total_users*100:.2f})")

    train_pairs = set(zip(train_df[args.user_col], train_df[args.item_col]))
    test_pairs = set(zip(test_df[args.user_col], test_df[args.item_col]))
    leaked = train_pairs & test_pairs

    print(f"should be 0: {len(leaked)}")

if __name__ == '__main__':
    main()
        
