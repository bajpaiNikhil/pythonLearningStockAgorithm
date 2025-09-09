import yfinance as yf
import datetime
import time
import threading
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import json


class Trade:
    """Represents a single trade transaction"""

    def __init__(self, action: str, symbol: str, quantity: int, price: float, timestamp: datetime.datetime,
                 trade_type: str = "MANUAL"):
        self.action = action  # 'BUY' or 'SELL'
        self.symbol = symbol
        self.quantity = quantity
        self.price = price
        self.timestamp = timestamp
        self.total_value = quantity * price
        self.trade_type = trade_type  # 'MANUAL' or 'AUTO'

    def __str__(self):
        type_indicator = "🤖" if self.trade_type == "AUTO" else "👤"
        return f"{type_indicator} {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')} - {self.action} {self.quantity} shares of {self.symbol} at ₹{self.price:.2f} (Total: ₹{self.total_value:.2f})"


class TechnicalAnalysis:
    """Technical analysis calculations for trading strategy"""

    @staticmethod
    def calculate_sma(data: pd.Series, period: int) -> pd.Series:
        """Calculate Simple Moving Average"""
        return data.rolling(window=period).mean()

    @staticmethod
    def calculate_rsi(data: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index"""
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def calculate_momentum(data: pd.Series, period: int = 12) -> pd.Series:
        """Calculate price momentum"""
        return data - data.shift(period)


class TradingStrategy:
    """Automated trading strategy based on technical indicators"""

    def __init__(self, short_ma_period: int = 5, long_ma_period: int = 20, rsi_period: int = 14,
                 momentum_period: int = 12):
        self.short_ma_period = short_ma_period
        self.long_ma_period = long_ma_period
        self.rsi_period = rsi_period
        self.momentum_period = momentum_period
        self.rsi_oversold = 30
        self.rsi_overbought = 70

    def analyze_data(self, price_data: pd.DataFrame) -> Dict:
        """Analyze price data and return technical indicators"""
        if len(price_data) < max(self.long_ma_period, self.rsi_period, self.momentum_period):
            return {"error": "Insufficient data for analysis"}

        close_prices = price_data['Close']

        # Calculate technical indicators
        short_ma = TechnicalAnalysis.calculate_sma(close_prices, self.short_ma_period)
        long_ma = TechnicalAnalysis.calculate_sma(close_prices, self.long_ma_period)
        rsi = TechnicalAnalysis.calculate_rsi(close_prices, self.rsi_period)
        momentum = TechnicalAnalysis.calculate_momentum(close_prices, self.momentum_period)

        # Get latest values
        latest_data = {
            'current_price': float(close_prices.iloc[-1]),
            'short_ma': float(short_ma.iloc[-1]) if not pd.isna(short_ma.iloc[-1]) else None,
            'long_ma': float(long_ma.iloc[-1]) if not pd.isna(long_ma.iloc[-1]) else None,
            'rsi': float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else None,
            'momentum': float(momentum.iloc[-1]) if not pd.isna(momentum.iloc[-1]) else None,
            'prev_short_ma': float(short_ma.iloc[-2]) if len(short_ma) > 1 and not pd.isna(short_ma.iloc[-2]) else None,
            'prev_long_ma': float(long_ma.iloc[-2]) if len(long_ma) > 1 and not pd.isna(long_ma.iloc[-2]) else None
        }

        return latest_data

    def should_buy(self, analysis: Dict) -> Tuple[bool, str]:
        """Determine if we should buy based on strategy"""
        if 'error' in analysis:
            return False, analysis['error']

        conditions = []
        reasons = []

        # Check if we have all required data
        required_fields = ['short_ma', 'long_ma', 'rsi', 'momentum', 'prev_short_ma', 'prev_long_ma']
        if any(analysis[field] is None for field in required_fields):
            return False, "Insufficient historical data for analysis"

        # Condition 1: Short MA crosses above Long MA
        ma_crossover = (analysis['short_ma'] > analysis['long_ma'] and
                        analysis['prev_short_ma'] <= analysis['prev_long_ma'])
        conditions.append(ma_crossover)
        if ma_crossover:
            reasons.append("✅ MA Crossover: Short MA crossed above Long MA")
        else:
            reasons.append(
                f"❌ MA Crossover: Short MA ({analysis['short_ma']:.2f}) vs Long MA ({analysis['long_ma']:.2f})")

        # Condition 2: RSI indicates oversold (< 30)
        rsi_oversold = analysis['rsi'] < self.rsi_oversold
        conditions.append(rsi_oversold)
        if rsi_oversold:
            reasons.append(f"✅ RSI Oversold: {analysis['rsi']:.2f} < {self.rsi_oversold}")
        else:
            reasons.append(f"❌ RSI Not Oversold: {analysis['rsi']:.2f}")

        # Condition 3: Momentum is positive
        positive_momentum = analysis['momentum'] > 0
        conditions.append(positive_momentum)
        if positive_momentum:
            reasons.append(f"✅ Positive Momentum: {analysis['momentum']:.2f}")
        else:
            reasons.append(f"❌ Negative Momentum: {analysis['momentum']:.2f}")

        should_buy = all(conditions)
        reason = f"BUY SIGNAL: {sum(conditions)}/3 conditions met\n" + "\n".join(reasons)

        return should_buy, reason

    def should_sell(self, analysis: Dict) -> Tuple[bool, str]:
        """Determine if we should sell based on strategy"""
        if 'error' in analysis:
            return False, analysis['error']

        conditions = []
        reasons = []

        # Check if we have all required data
        required_fields = ['short_ma', 'long_ma', 'rsi', 'momentum', 'prev_short_ma', 'prev_long_ma']
        if any(analysis[field] is None for field in required_fields):
            return False, "Insufficient historical data for analysis"

        # Condition 1: Short MA drops below Long MA
        ma_crossunder = (analysis['short_ma'] < analysis['long_ma'] and
                         analysis['prev_short_ma'] >= analysis['prev_long_ma'])
        conditions.append(ma_crossunder)
        if ma_crossunder:
            reasons.append("✅ MA Crossunder: Short MA dropped below Long MA")
        else:
            reasons.append(
                f"❌ MA Crossunder: Short MA ({analysis['short_ma']:.2f}) vs Long MA ({analysis['long_ma']:.2f})")

        # Condition 2: RSI indicates overbought (> 70)
        rsi_overbought = analysis['rsi'] > self.rsi_overbought
        conditions.append(rsi_overbought)
        if rsi_overbought:
            reasons.append(f"✅ RSI Overbought: {analysis['rsi']:.2f} > {self.rsi_overbought}")
        else:
            reasons.append(f"❌ RSI Not Overbought: {analysis['rsi']:.2f}")

        # Condition 3: Momentum is negative
        negative_momentum = analysis['momentum'] < 0
        conditions.append(negative_momentum)
        if negative_momentum:
            reasons.append(f"✅ Negative Momentum: {analysis['momentum']:.2f}")
        else:
            reasons.append(f"❌ Positive Momentum: {analysis['momentum']:.2f}")

        should_sell = all(conditions)
        reason = f"SELL SIGNAL: {sum(conditions)}/3 conditions met\n" + "\n".join(reasons)

        return should_sell, reason


class PaperTrader:
    """Enhanced paper trading system with automated strategy"""

    def __init__(self, initial_balance: float = 1000.0, stock_symbol: str = "RELIANCE.NS"):
        self.initial_balance = initial_balance
        self.cash_balance = initial_balance
        self.stock_symbol = stock_symbol
        self.shares_held = 0
        self.transaction_history: List[Trade] = []
        self.average_buy_price = 0.0

        # Strategy components
        self.strategy = TradingStrategy()
        self.auto_trading_enabled = False
        self.monitoring_thread = None
        self.stop_monitoring = threading.Event()
        self.last_signal_time = None
        self.signal_cooldown = 60  # seconds between signals

        print(f"🏦 Enhanced Paper Trading System Initialized!")
        print(f"💰 Initial Balance: ₹{self.initial_balance}")
        print(f"📈 Tracking Stock: {self.stock_symbol}")
        print(f"🤖 Strategy: MA Crossover + RSI + Momentum")
        print("-" * 50)

    def get_historical_data(self, period: str = "1mo", interval: str = "1d") -> Optional[pd.DataFrame]:
        """Fetch historical stock data for analysis"""
        try:
            stock = yf.Ticker(self.stock_symbol)
            hist = stock.history(period=period, interval=interval)
            if not hist.empty:
                return hist
            return None
        except Exception as e:
            print(f"❌ Error fetching historical data: {e}")
            return None

    def get_current_price(self) -> float:
        """Fetch current stock price"""
        try:
            stock = yf.Ticker(self.stock_symbol)
            hist = stock.history(period="1d", interval="1m")
            if not hist.empty:
                return float(hist['Close'].iloc[-1])
            else:
                hist = stock.history(period="5d")
                return float(hist['Close'].iloc[-1])
        except Exception as e:
            print(f"❌ Error fetching stock price: {e}")
            import random
            return round(random.uniform(2000, 3000), 2)

    def analyze_market(self) -> Dict:
        """Analyze current market conditions"""
        historical_data = self.get_historical_data(period="3mo", interval="1d")
        if historical_data is None:
            return {"error": "Unable to fetch historical data"}

        return self.strategy.analyze_data(historical_data)

    def check_trading_signals(self) -> Tuple[str, str]:
        """Check for buy/sell signals"""
        analysis = self.analyze_market()

        if 'error' in analysis:
            return "HOLD", analysis['error']

        # Check cooldown period
        if (self.last_signal_time and
                (datetime.datetime.now() - self.last_signal_time).seconds < self.signal_cooldown):
            return "HOLD", "Signal cooldown period active"

        should_buy, buy_reason = self.strategy.should_buy(analysis)
        should_sell, sell_reason = self.strategy.should_sell(analysis)

        if should_buy and self.shares_held == 0:  # Only buy if we don't have shares
            return "BUY", buy_reason
        elif should_sell and self.shares_held > 0:  # Only sell if we have shares
            return "SELL", sell_reason
        else:
            return "HOLD", f"Current Analysis:\nRSI: {analysis.get('rsi', 'N/A'):.2f}\nShort MA: {analysis.get('short_ma', 'N/A'):.2f}\nLong MA: {analysis.get('long_ma', 'N/A'):.2f}\nMomentum: {analysis.get('momentum', 'N/A'):.2f}"

    def execute_auto_trade(self, signal: str, reason: str):
        """Execute automatic trades based on signals"""
        if signal == "BUY" and self.cash_balance > 0:
            # Calculate maximum shares we can buy
            current_price = self.get_current_price()
            max_shares = int(self.cash_balance // current_price)

            if max_shares > 0:
                print(f"\n🤖 AUTOMATED BUY SIGNAL DETECTED!")
                print(f"📊 Reason: {reason}")
                success = self.buy_stock(max_shares, trade_type="AUTO")
                if success:
                    self.last_signal_time = datetime.datetime.now()

        elif signal == "SELL" and self.shares_held > 0:
            print(f"\n🤖 AUTOMATED SELL SIGNAL DETECTED!")
            print(f"📊 Reason: {reason}")
            success = self.sell_stock(self.shares_held, trade_type="AUTO")
            if success:
                self.last_signal_time = datetime.datetime.now()

    def monitor_market(self):
        """Continuously monitor market for trading signals"""
        print("🔄 Market monitoring started...")

        while not self.stop_monitoring.is_set():
            try:
                if self.auto_trading_enabled:
                    signal, reason = self.check_trading_signals()
                    current_time = datetime.datetime.now().strftime("%H:%M:%S")

                    if signal in ["BUY", "SELL"]:
                        print(f"\n⚡ [{current_time}] {signal} SIGNAL DETECTED!")
                        self.execute_auto_trade(signal, reason)
                    elif signal == "HOLD":
                        print(f"📊 [{current_time}] Market Analysis: HOLD {reason}")
                        if "Current Analysis:" in reason:
                            print(reason.split("Current Analysis:")[1].strip())

                # Wait for 60 seconds before next check
                self.stop_monitoring.wait(60)

            except Exception as e:
                print(f"❌ Error in market monitoring: {e}")
                time.sleep(10)

        print("🛑 Market monitoring stopped.")

    def start_auto_trading(self):
        """Start automated trading"""
        if self.auto_trading_enabled:
            print("🤖 Auto-trading is already enabled!")
            return

        self.auto_trading_enabled = True
        self.stop_monitoring.clear()
        self.monitoring_thread = threading.Thread(target=self.monitor_market, daemon=True)
        self.monitoring_thread.start()
        print("🤖 Automated trading started! Monitoring every 10 seconds...")

    def stop_auto_trading(self):
        """Stop automated trading"""
        if not self.auto_trading_enabled:
            print("🤖 Auto-trading is already disabled!")
            return

        self.auto_trading_enabled = False
        self.stop_monitoring.set()
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=2)
        print("🛑 Automated trading stopped.")

    def check_balance(self):
        """Display current balance and holdings with technical analysis"""
        current_price = self.get_current_price()
        stock_value = self.shares_held * current_price
        total_portfolio_value = self.cash_balance + stock_value

        print("\n💼 PORTFOLIO SUMMARY")
        print("=" * 40)
        print(f"💵 Cash Balance: ₹{self.cash_balance:.2f}")
        print(f"📊 Stock Holdings: {self.shares_held} shares of {self.stock_symbol}")
        print(f"💹 Current Stock Price: ₹{current_price:.2f}")
        print(f"📈 Stock Value: ₹{stock_value:.2f}")
        print(f"🏆 Total Portfolio Value: ₹{total_portfolio_value:.2f}")

        # Calculate overall PnL
        total_gain_loss = total_portfolio_value - self.initial_balance
        gain_loss_percentage = (total_gain_loss / self.initial_balance) * 100

        if total_gain_loss >= 0:
            print(f"📈 Total Gain: ₹{total_gain_loss:.2f} ({gain_loss_percentage:.2f}%)")
        else:
            print(f"📉 Total Loss: ₹{abs(total_gain_loss):.2f} ({abs(gain_loss_percentage):.2f}%)")

        # Show current market analysis
        analysis = self.analyze_market()
        if 'error' not in analysis:
            print(f"\n📊 TECHNICAL ANALYSIS")
            print("-" * 20)
            print(f"RSI: {analysis.get('rsi', 'N/A'):.2f}")
            print(f"Short MA ({self.strategy.short_ma_period}d): ₹{analysis.get('short_ma', 'N/A'):.2f}")
            print(f"Long MA ({self.strategy.long_ma_period}d): ₹{analysis.get('long_ma', 'N/A'):.2f}")
            print(f"Momentum ({self.strategy.momentum_period}d): {analysis.get('momentum', 'N/A'):.2f}")

        print(f"\n🤖 Auto-Trading: {'ON' if self.auto_trading_enabled else 'OFF'}")
        print("=" * 40)

    def buy_stock(self, quantity: int, trade_type: str = "MANUAL") -> bool:
        """Buy specified quantity of shares"""
        current_price = self.get_current_price()
        total_cost = quantity * current_price

        prefix = "🤖" if trade_type == "AUTO" else "🛒"
        print(f"\n{prefix} BUY ORDER: {quantity} shares at ₹{current_price:.2f}")
        print(f"💰 Total Cost: ₹{total_cost:.2f}")

        if total_cost > self.cash_balance:
            print(f"❌ INSUFFICIENT FUNDS!")
            print(f"   Required: ₹{total_cost:.2f}")
            print(f"   Available: ₹{self.cash_balance:.2f}")
            return False

        # Execute the buy order
        self.cash_balance -= total_cost

        # Update average buy price
        if self.shares_held == 0:
            self.average_buy_price = current_price
        else:
            total_investment = (self.shares_held * self.average_buy_price) + total_cost
            total_shares = self.shares_held + quantity
            self.average_buy_price = total_investment / total_shares

        self.shares_held += quantity

        # Record transaction
        trade = Trade("BUY", self.stock_symbol, quantity, current_price, datetime.datetime.now(), trade_type)
        self.transaction_history.append(trade)

        print(f"✅ BUY ORDER EXECUTED!")
        print(f"💵 Remaining Cash: ₹{self.cash_balance:.2f}")
        print(f"📊 Total Shares: {self.shares_held}")

        return True

    def sell_stock(self, quantity: int, trade_type: str = "MANUAL") -> bool:
        """Sell specified quantity of shares"""
        if quantity > self.shares_held:
            print(f"❌ INSUFFICIENT SHARES!")
            print(f"   Trying to sell: {quantity} shares")
            print(f"   Available: {self.shares_held} shares")
            return False

        current_price = self.get_current_price()
        total_value = quantity * current_price

        prefix = "🤖" if trade_type == "AUTO" else "💸"
        print(f"\n{prefix} SELL ORDER: {quantity} shares at ₹{current_price:.2f}")
        print(f"💰 Total Value: ₹{total_value:.2f}")

        # Calculate PnL for this trade
        cost_basis = quantity * self.average_buy_price
        trade_pnl = total_value - cost_basis

        # Execute the sell order
        self.cash_balance += total_value
        self.shares_held -= quantity

        # Record transaction
        trade = Trade("SELL", self.stock_symbol, quantity, current_price, datetime.datetime.now(), trade_type)
        self.transaction_history.append(trade)

        print(f"✅ SELL ORDER EXECUTED!")
        print(f"💵 Cash Balance: ₹{self.cash_balance:.2f}")
        print(f"📊 Remaining Shares: {self.shares_held}")

        if trade_pnl >= 0:
            print(f"📈 Trade Profit: ₹{trade_pnl:.2f}")
        else:
            print(f"📉 Trade Loss: ₹{abs(trade_pnl):.2f}")

        return True

    def show_transaction_history(self):
        """Display all transaction history"""
        print("\n📋 TRANSACTION HISTORY")
        print("=" * 70)

        if not self.transaction_history:
            print("No transactions yet.")
            return

        manual_trades = [t for t in self.transaction_history if t.trade_type == "MANUAL"]
        auto_trades = [t for t in self.transaction_history if t.trade_type == "AUTO"]

        for i, trade in enumerate(self.transaction_history, 1):
            print(f"{i:2d}. {trade}")

        print("=" * 70)
        print(f"📊 Total: {len(self.transaction_history)} | 👤 Manual: {len(manual_trades)} | 🤖 Auto: {len(auto_trades)}")

    def show_strategy_analysis(self):
        """Show detailed strategy analysis"""
        print("\n🧠 STRATEGY ANALYSIS")
        print("=" * 50)

        analysis = self.analyze_market()
        if 'error' in analysis:
            print(f"❌ {analysis['error']}")
            return

        print(f"📊 Current Price: ₹{analysis['current_price']:.2f}")
        print(f"📈 Short MA ({self.strategy.short_ma_period}d): ₹{analysis.get('short_ma', 0):.2f}")
        print(f"📉 Long MA ({self.strategy.long_ma_period}d): ₹{analysis.get('long_ma', 0):.2f}")
        print(f"⚡ RSI: {analysis.get('rsi', 0):.2f}")
        print(f"🚀 Momentum: {analysis.get('momentum', 0):.2f}")

        # Get buy/sell signals
        should_buy, buy_reason = self.strategy.should_buy(analysis)
        should_sell, sell_reason = self.strategy.should_sell(analysis)

        print(f"\n🔍 SIGNAL ANALYSIS:")
        print("-" * 30)
        if should_buy:
            print("🟢 BUY SIGNAL ACTIVE")
            print(buy_reason)
        elif should_sell:
            print("🔴 SELL SIGNAL ACTIVE")
            print(sell_reason)
        else:
            print("🟡 HOLD - No clear signal")

        print("=" * 50)

    def performance_summary(self):
        """Show detailed performance analysis"""
        current_price = self.get_current_price()
        current_portfolio_value = self.cash_balance + (self.shares_held * current_price)

        print("\n📊 PERFORMANCE SUMMARY")
        print("=" * 40)
        print(f"💰 Initial Investment: ₹{self.initial_balance:.2f}")
        print(f"🏆 Current Portfolio Value: ₹{current_portfolio_value:.2f}")

        total_return = current_portfolio_value - self.initial_balance
        return_percentage = (total_return / self.initial_balance) * 100

        if total_return >= 0:
            print(f"📈 Total Return: +₹{total_return:.2f} (+{return_percentage:.2f}%)")
        else:
            print(f"📉 Total Return: -₹{abs(total_return):.2f} (-{abs(return_percentage):.2f}%)")

        # Trading statistics
        manual_trades = [t for t in self.transaction_history if t.trade_type == "MANUAL"]
        auto_trades = [t for t in self.transaction_history if t.trade_type == "AUTO"]
        buy_trades = [t for t in self.transaction_history if t.action == "BUY"]
        sell_trades = [t for t in self.transaction_history if t.action == "SELL"]

        print(f"👤 Manual Trades: {len(manual_trades)}")
        print(f"🤖 Auto Trades: {len(auto_trades)}")
        print(f"🛒 Buy Orders: {len(buy_trades)}")
        print(f"💸 Sell Orders: {len(sell_trades)}")
        print(f"📊 Current Position: {self.shares_held} shares")

        if self.shares_held > 0:
            unrealized_pnl = (current_price - self.average_buy_price) * self.shares_held
            if unrealized_pnl >= 0:
                print(f"📈 Unrealized P&L: +₹{unrealized_pnl:.2f}")
            else:
                print(f"📉 Unrealized P&L: -₹{abs(unrealized_pnl):.2f}")

        print("=" * 40)

    def save_portfolio(self, filename: str = "portfolio.json"):
        """Save portfolio state to file"""
        portfolio_data = {
            "cash_balance": self.cash_balance,
            "shares_held": self.shares_held,
            "stock_symbol": self.stock_symbol,
            "initial_balance": self.initial_balance,
            "average_buy_price": self.average_buy_price,
            "auto_trading_enabled": self.auto_trading_enabled,
            "transactions": [
                {
                    "action": trade.action,
                    "symbol": trade.symbol,
                    "quantity": trade.quantity,
                    "price": trade.price,
                    "timestamp": trade.timestamp.isoformat(),
                    "trade_type": trade.trade_type
                }
                for trade in self.transaction_history
            ]
        }

        try:
            with open(filename, 'w') as f:
                json.dump(portfolio_data, f, indent=2)
            print(f"💾 Portfolio saved to {filename}")
        except Exception as e:
            print(f"❌ Error saving portfolio: {e}")


def main():
    """Main function to run the enhanced paper trading system"""
    print("🚀 Welcome to Enhanced Paper Trading System with AI Strategy!")
    print("=" * 60)

    # Initialize trader
    trader = PaperTrader(initial_balance=1000.0, stock_symbol="RELIANCE.NS")

    try:
        while True:
            print("\n📱 ENHANCED TRADING MENU")
            print("-" * 30)
            print("1.  Check Balance & Portfolio")
            print("2.  Manual Buy Stock")
            print("3.  Manual Sell Stock")
            print("4.  View Transaction History")
            print("5.  Performance Summary")
            print("6.  Get Current Stock Price")
            print("7.  Strategy Analysis")
            print("8.  Start Auto-Trading")
            print("9.  Stop Auto-Trading")
            print("10. Check Trading Signals")
            print("11. Save Portfolio")
            print("12. Exit")

            try:
                choice = input("\n👉 Enter your choice (1-12): ").strip()

                if choice == '1':
                    trader.check_balance()

                elif choice == '2':
                    try:
                        quantity = int(input("📈 Enter quantity to buy: "))
                        if quantity <= 0:
                            print("❌ Quantity must be positive!")
                            continue
                        trader.buy_stock(quantity, "MANUAL")
                    except ValueError:
                        print("❌ Please enter a valid number!")

                elif choice == '3':
                    try:
                        quantity = int(input("📉 Enter quantity to sell: "))
                        if quantity <= 0:
                            print("❌ Quantity must be positive!")
                            continue
                        trader.sell_stock(quantity, "MANUAL")
                    except ValueError:
                        print("❌ Please enter a valid number!")

                elif choice == '4':
                    trader.show_transactio1n_history()

                elif choice == '5':
                    trader.performance_summary()

                elif choice == '6':
                    current_price = trader.get_current_price()
                    print(f"\n💹 Current {trader.stock_symbol} Price: ₹{current_price:.2f}")

                elif choice == '7':
                    trader.show_strategy_analysis()

                elif choice == '8':
                    trader.start_auto_trading()

                elif choice == '9':
                    trader.stop_auto_trading()

                elif choice == '10':
                    signal, reason = trader.check_trading_signals()
                    print(f"\n📊 CURRENT SIGNAL: {signal}")
                    print(f"📝 Analysis:\n{reason}")

                elif choice == '11':
                    trader.save_portfolio()

                elif choice == '12':
                    print("\n👋 Shutting down trading system...")
                    trader.stop_auto_trading()
                    print("💰 Final Portfolio Status:")
                    trader.check_balance()
                    trader.performance_summary()
                    break

                else:
                    print("❌ Invalid choice! Please select 1-12.")

            except KeyboardInterrupt:
                print("\n\n👋 Goodbye! Trading session ended.")
                trader.stop_auto_trading()
                break
            except Exception as e:
                print(f"❌ An error occurred: {e}")

    except KeyboardInterrupt:
        print("\n\n🛑 System interrupted. Cleaning up...")
        trader.stop_auto_trading()
    finally:
        print("🔚 Trading system shutdown complete.")


if __name__ == "__main__":
    # Install required packages reminder
    required_packages = ["yfinance", "pandas", "numpy"]
    print("📦 Required packages: " + ", ".join(required_packages))
    print("💡 Install with: pip install " + " ".join(required_packages))
    print("-" * 60)

    main()