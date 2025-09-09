import yfinance as yf
import pandas as pd


# with open('ind_nifty50list_numbersCSV.csv', 'r', encoding='ISO-8859-1') as f:
#     for i in range(20):
# #         print(f.readline())
#
#
# # Read and clean tickers
# df = pd.read_csv('ind_nifty50list_numbersCSV.csv', encoding='ISO-8859-1', skiprows=1)
# nifty50_tickers = df['Symbol'].apply(lambda x: x.replace('-', '') + '.NS').tolist()
#
# # Fetch data safely
# data = yf.Tickers(" ".join(nifty50_tickers))
#
# all_info = {}
# for ticker in nifty50_tickers:
#     try:
#         info = data.tickers[ticker].info
#         if info:  # only add if info is not empty
#             all_info[ticker] = info
#     except Exception as e:
#         print(f"Failed to fetch {ticker}: {e}")
#
# # Convert to DataFrame
# df_info = pd.DataFrame.from_dict(all_info, orient='index')
# df_selected = df_info[['regularMarketPrice', 'marketCap', 'volume', 'previousClose']]
# print(df_selected)
#
# # Save to CSV
# df_selected.to_csv('nifty50_data.csv')
# print("✅ Data saved to nifty50_data.csv")