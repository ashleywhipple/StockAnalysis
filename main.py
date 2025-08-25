# main.py
import sys
import argparse
from app.stock_analysis import (
    analyze_stock,
    plot_vs_benchmark,
    print_valuation,
    print_company_brief,
)

def main():
    parser = argparse.ArgumentParser(description="Invest Buddy — quick stock analysis")
    parser.add_argument("ticker", nargs="?", help="Ticker symbol, e.g. AAPL")
    parser.add_argument("-p", "--period", default="6mo",
                        help="Price history period (e.g., 1mo, 3mo, 6mo, 1y, 2y)")
    parser.add_argument("-b", "--benchmark", default="SPY",
                        help="Benchmark ticker (default: SPY)")
    parser.add_argument("-r", "--riskfree", type=float, default=0.05,
                        help="Annual risk-free rate (default: 0.05 = 5%)")
    parser.add_argument("--no-plot", action="store_true", help="Skip the chart")
    args = parser.parse_args()

    ticker = (args.ticker or input("Enter a stock ticker (e.g., AAPL, NVDA): ")).strip().upper()
    if not ticker:
        print("Ticker cannot be empty.")
        sys.exit(1)

    # 1) Analyze
    result = analyze_stock(ticker, period=args.period, rf_annual=args.riskfree)
    if isinstance(result, dict) and result.get("error"):
        print(result["error"])
        sys.exit(1)

    print("\n📈 Stock Analysis Results")
    for k in ("ticker", "period", "recommendation", "momentum", "trend",
              "max_drawdown", "risk", "sharpe_ratio", "sharpe_label"):
        print(f"{k:>16}: {result[k]}")

    # 2) Plot vs benchmark
    if not args.no_plot:
        plot_vs_benchmark(ticker, benchmark=args.benchmark, period=args.period)

    # 3) Valuation + Company brief
    print_valuation(ticker)
    print_company_brief(ticker)   # <- this is the new, short overview


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted. Bye!")
