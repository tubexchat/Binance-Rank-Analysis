import pandas as pd
import requests
import time
import os
from datetime import datetime, timezone

# Configuration
INPUT_FILE = 'data/all_snapshots_history.csv'
OUTPUT_FILE = 'data/contract_klines_4h.csv'
BASE_URL = 'https://fapi.binance.com'
INTERVAL = '4h'

def get_klines(symbol, start_time, end_time=None):
    """
    Fetch klines from Binance Futures API.
    start_time: ms timestamp
    end_time: ms timestamp (optional)
    """
    klines = []
    limit = 1500
    current_start = start_time
    
    while True:
        params = {
            'symbol': symbol,
            'interval': INTERVAL,
            'startTime': current_start,
            'limit': limit
        }
        if end_time:
            params['endTime'] = end_time
            
        try:
            response = requests.get(f"{BASE_URL}/fapi/v1/klines", params=params)
            # Handle potential rate limits or bans
            if response.status_code == 429:
                print(f"Rate limit hit for {symbol}, sleeping...")
                time.sleep(10)
                continue
                
            response.raise_for_status()
            data = response.json()
            
            if not data:
                break
                
            klines.extend(data)
            
            # Update start time to the last candle close time + 1ms
            # data item format: [open_time, open, high, low, close, vol, close_time, ...]
            # Close time is index 6
            last_close_time = data[-1][6]
            current_start = last_close_time + 1
            
            # If we returned fewer than limit, we are likely at the end
            if len(data) < limit:
                break
            if end_time and current_start > end_time:
                break
                
            time.sleep(0.1) # Be nice to the API
            
        except Exception as e:
            print(f"Error fetching {symbol}: {e}")
            time.sleep(2)
            break
            
    return klines

def main():
    if not os.path.exists(INPUT_FILE):
        print(f"File {INPUT_FILE} not found.")
        return

    print("Reading input file...")
    try:
        df = pd.read_csv(INPUT_FILE)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    # Clean Timestamp
    # The format is "2026-02-06 07:43:35.110388+00"
    # Ensure we handle errors or weird formats
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df = df.dropna(subset=['Timestamp'])

    if df.empty:
        print("No valid data found in CSV.")
        return
    
    # Filter symbols >100 occurrences
    print("Screening contracts (must appear > 24 times)...")
    symbol_counts = df['Symbol'].value_counts()
    valid_symbols = symbol_counts[symbol_counts > 24].index.tolist()
    
    print("-" * 30)
    print("Screening Results:")
    print(f"Total Unique Symbols in CSV: {len(symbol_counts)}")
    print(f"Symbols passing filter (> 24 occurrences): {len(valid_symbols)}")
    if valid_symbols:
        print(f"Valid Symbols: {valid_symbols}")
    else:
        print("No symbols passed the filter.")
        return
    print("-" * 30)

    # Filter the dataframe
    df_filtered = df[df['Symbol'].isin(valid_symbols)]
    
    # 1. Deduplicate contract names and find first appearance (on filtered data)
    print("Finding first appearance for filtered contracts...")
    first_seen = df_filtered.groupby('Symbol')['Timestamp'].min().reset_index()
    
    all_data = []
    total_symbols = len(first_seen)
    
    print(f"Found {total_symbols} unique symbols to process.")

    # Target columns for output
    columns = [
        'Symbol', 'Open Time', 'Open', 'High', 'Low', 'Close', 'Volume', 
        'Close Time', 'Quote Asset Volume', 'Number of Trades', 
        'Taker Buy Base Asset Volume', 'Taker Buy Quote Asset Volume', 'Ignore'
    ]

    for index, row in first_seen.iterrows():
        symbol = row['Symbol']
        start_date = row['Timestamp']
        
        # Convert start_date to ms timestamp
        # int(dt.timestamp() * 1000)
        start_ts = int(start_date.timestamp() * 1000)
        
        print(f"[{index+1}/{total_symbols}] Fetching {symbol} from {start_date}...")
        
        klines = get_klines(symbol, start_ts)
        
        for k in klines:
            # Prepend Symbol
            all_data.append([symbol] + k)
            
    if not all_data:
        print("No kline data fetched.")
        return

    print("Compiling data...")
    result_df = pd.DataFrame(all_data, columns=columns)
    
    # Add readable date
    result_df.insert(2, 'Open Date', pd.to_datetime(result_df['Open Time'], unit='ms'))
    
    print(f"Saving to {OUTPUT_FILE}...")
    result_df.to_csv(OUTPUT_FILE, index=False)
    print("Done.")

if __name__ == "__main__":
    main()
