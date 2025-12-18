import numpy as np
from config import HestonParams, GridConfig
from solver import HestonADI
from market_data import MarketData
import viz
from datetime import datetime

def run_analysis(ticker):
    print(f"\n{'='*40}")
    print(f"ANALYZING: {ticker}")
    print(f"{'='*40}")

    # 1. Fetch Dynamic Market Data
    md = MarketData(ticker)
    S0 = md.get_current_spot()

    if S0 == 100.0 and ticker != "AMD": # Simple check if fetch failed
        print(f"Warning: Could not fetch live price for {ticker}. Using fallback.")

    r = md.get_risk_free_rate()

    # Fetch Expiry and Volatility dynamically
    # This ensures TSLA gets high vol and SPY gets low vol
    exp_date_str, v0_market = md.get_market_init_params()

    if exp_date_str is None:
        print("Error: Options chain not found.")
        return

    # Calculate Time to Maturity
    T = (datetime.strptime(exp_date_str, "%Y-%m-%d") - datetime.now()).days / 365.0
    if T < 0.005: T = 0.005

    # 2. Configure Parameters (Stable Manual Mode)
    # We use market S0 and v0, but keep the "Heston Behavior" params fixed.
    # These are the "Goldilocks" defaults that work well for standard equities.
    params = HestonParams(
        S0=S0,
        K=S0,           # Pricing ATM Put
        T=T,            # Dynamic Time
        r=r,
        q=0.0,          # Conservative: Assume 0 dividend for generic stocks
        kappa=2.0,      # Mean Reversion Speed (Standard)
        theta=0.04,     # Long-term Var (Standard 20%)
        sigma=0.3,      # Vol of Vol (Standard)
        rho=-0.7,       # Correlation (Standard Leverage Effect)
        v0=v0_market,   # <--- DYNAMIC: Uses the stock's actual volatility
        is_call=False,
        is_american=True
    )

    print(f"Spot: ${S0:.2f} | Strike: ${params.K:.2f}")
    print(f"Expiry: {exp_date_str} (T={T:.4f} yrs)")
    print(f"Market Vol: {np.sqrt(params.v0)*100:.1f}% (v0={params.v0:.4f})")

    # 3. Configure Grid (High Res for smooth presentation)
    grid = GridConfig(
        N_S=200,
        N_v=80,
        N_t=80,
        S_max_ratio=3.0,
        use_non_uniform=True
    )

    # 4. Solve
    print("\nRunning ADI Solver...")
    solver = HestonADI(params, grid)
    price_surface = solver.solve()

    # 5. Results
    s_idx = np.abs(solver.S - params.S0).argmin()
    v_idx = np.abs(solver.v - params.v0).argmin()
    price = price_surface[v_idx, s_idx]

    d, g, v = solver.compute_greeks(price_surface)

    print(f"\nFINAL PRICE (ATM Put): ${price:.4f}")
    print(f"Delta: {d[v_idx, s_idx]:.4f}")
    print(f"Gamma: {g[v_idx, s_idx]:.4f}")
    print(f"Vega:  {v[v_idx, s_idx]:.4f}")

    # 6. Visualize
    viz.plot_price_surface(solver.S, solver.v, price_surface, f"{ticker} Option Surface")
    viz.plot_exercise_boundary(solver.S, solver.v, price_surface, params.K)

if __name__ == "__main__":
    while True:
        user_input = input("\nEnter Ticker (e.g. SPY, NVDA, TSLA) or 'q' to quit: ").upper()
        if user_input == 'Q':
            break
        try:
            run_analysis(user_input)
        except Exception as e:
            print(f"An error occurred: {e}")