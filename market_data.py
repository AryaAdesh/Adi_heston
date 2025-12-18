import yfinance as yf
import numpy as np
from datetime import datetime

class MarketData:
    def __init__(self, ticker_symbol):
        self.ticker = yf.Ticker(ticker_symbol)

    def get_current_spot(self):
        try:
            return self.ticker.fast_info['last_price']
        except:
            hist = self.ticker.history(period="1d")
            return hist["Close"].iloc[-1] if not hist.empty else 100.0

    def get_risk_free_rate(self):
        try:
            # 13-week T-bill
            return yf.Ticker("^IRX").history(period="1d")["Close"].iloc[-1] / 100.0
        except:
            return 0.04

    def get_market_init_params(self):
        """
        Smart fetcher. Returns:
        - Expiry date string (~3 weeks out)
        - Initial Variance estimate (v0) from market ATM Vol
        """
        try:
            spot = self.get_current_spot()

            # 1. Find a good expiry (20-60 days out)
            found_date = None
            for date_str in self.ticker.options:
                days = (datetime.strptime(date_str, "%Y-%m-%d") - datetime.now()).days
                if 20 < days < 60:
                    found_date = date_str
                    break
            if not found_date:
                found_date = self.ticker.options[0] # Fallback to nearest

            # 2. Get ATM Implied Volatility
            chain = self.ticker.option_chain(found_date)
            puts = chain.puts
            # Find strike closest to Spot
            atm_row = puts.iloc[(puts['strike'] - spot).abs().argsort()[:1]]

            if not atm_row.empty:
                iv = atm_row['impliedVolatility'].values[0]
                # Sanity check: IV shouldn't be 0 or > 200% usually
                if iv < 0.01: iv = 0.2
            else:
                iv = 0.2 # Default 20%

            return found_date, iv**2 # Return Variance (Vol^2)

        except Exception as e:
            print(f"Data Fetch Error: {e}")
            return None, 0.04