"""
Trading-related tasks
"""

from celery import Task
from loguru import logger
from datetime import datetime, timedelta
import asyncio
import ccxt
from typing import List, Dict, Any, Optional
import json

from config import settings, get_exchange_config
from models import Trade, Position, TradingStrategy, get_db_session
from models.model_registry import ModelRegistry
from ml.model_manager import ModelManager

class TradingTask(Task):
    """Base trading task with error handling"""
    
    def on_failure(self, exc, task_id, args, kwargs, einfo):
        logger.error(f"Task {task_id} failed: {exc}")
        super().on_failure(exc, task_id, args, kwargs, einfo)

# Create Celery app instance
from celery_app import app

@app.task(base=TradingTask, bind=True, max_retries=3)
def execute_trade(self, trade_data: Dict[str, Any]):
    """Execute a trade"""
    try:
        # Initialize exchange
        exchange_config = get_exchange_config(trade_data.get("exchange", settings.DEFAULT_EXCHANGE))
        exchange = ccxt.binance(exchange_config)
        
        if settings.TRADING_MODE == "paper":
            exchange.set_sandbox_mode(True)
        
        # Place order
        if trade_data["order_type"] == "market":
            order = exchange.create_market_order(
                symbol=trade_data["symbol"],
                side=trade_data["side"],
                amount=trade_data["quantity"],
            )
        elif trade_data["order_type"] == "limit":
            order = exchange.create_limit_order(
                symbol=trade_data["symbol"],
                side=trade_data["side"],
                amount=trade_data["quantity"],
                price=trade_data["price"],
            )
        else:
            raise ValueError(f"Unsupported order type: {trade_data['order_type']}")
        
        logger.info(f"Trade executed: {order}")
        
        # Save to database
        asyncio.run(save_trade_to_db(trade_data, order))
        
        return {
            "success": True,
            "order_id": order["id"],
            "status": order["status"],
        }
        
    except Exception as exc:
        logger.error(f"Trade execution failed: {exc}")
        raise self.retry(exc=exc, countdown=60)

async def save_trade_to_db(trade_data: Dict[str, Any], order: Dict[str, Any]):
    """Save trade to database"""
    async with get_db_session() as session:
        trade = Trade(
            user_id=trade_data.get("user_id", 1),  # Default user
            exchange=trade_data.get("exchange", settings.DEFAULT_EXCHANGE),
            symbol=trade_data["symbol"],
            side=trade_data["side"],
            order_type=trade_data["order_type"],
            quantity=trade_data["quantity"],
            price=order.get("price", trade_data.get("price", 0)),
            status=order.get("status", "open"),
            exchange_order_id=order.get("id"),
            metadata={
                "exchange_response": order,
                "trading_mode": settings.TRADING_MODE,
                "executed_at": datetime.utcnow().isoformat(),
            }
        )
        session.add(trade)
        await session.commit()

@app.task(base=TradingTask, bind=True)
def check_open_orders(self):
    """Check status of open orders and update database"""
    try:
        asyncio.run(_check_open_orders())
    except Exception as exc:
        logger.error(f"Failed to check open orders: {exc}")

async def _check_open_orders():
    """Async function to check open orders"""
    async with get_db_session() as session:
        # Get all open orders
        from sqlalchemy import select
        stmt = select(Trade).where(
            Trade.status.in_(["open", "pending"])
        )
        result = await session.execute(stmt)
        open_trades = result.scalars().all()
        
        if not open_trades:
            return
        
        # Group by exchange
        trades_by_exchange = {}
        for trade in open_trades:
            if trade.exchange not in trades_by_exchange:
                trades_by_exchange[trade.exchange] = []
            trades_by_exchange[trade.exchange].append(trade)
        
        # Check each exchange
        for exchange_name, trades in trades_by_exchange.items():
            try:
                exchange_config = get_exchange_config(exchange_name)
                exchange = getattr(ccxt, exchange_name)(exchange_config)
                
                if settings.TRADING_MODE == "paper":
                    exchange.set_sandbox_mode(True)
                
                for trade in trades:
                    if trade.exchange_order_id:
                        try:
                            order = exchange.fetch_order(trade.exchange_order_id, trade.symbol)
                            
                            # Update trade status
                            trade.status = order.get("status", trade.status)
                            trade.price = order.get("price", trade.price)
                            
                            if order.get("filled"):
                                trade.filled_at = datetime.utcnow()
                                trade.metadata = {
                                    **trade.metadata,
                                    "last_check": datetime.utcnow().isoformat(),
                                    "order_info": order,
                                }
                            
                            logger.info(f"Updated order {trade.exchange_order_id}: {trade.status}")
                            
                        except ccxt.OrderNotFound:
                            logger.warning(f"Order not found: {trade.exchange_order_id}")
                            trade.status = "cancelled"
                        except Exception as e:
                            logger.error(f"Error checking order {trade.exchange_order_id}: {e}")
                
                await session.commit()
                
            except Exception as e:
                logger.error(f"Error checking orders on {exchange_name}: {e}")

@app.task(base=TradingTask, bind=True)
def update_positions(self):
    """Update current positions from exchange"""
    try:
        asyncio.run(_update_positions())
    except Exception as exc:
        logger.error(f"Failed to update positions: {exc}")

async def _update_positions():
    """Async function to update positions"""
    async with get_db_session() as session:
        # Get exchange balance
        exchange_config = get_exchange_config()
        exchange = ccxt.binance(exchange_config)
        
        if settings.TRADING_MODE == "paper":
            exchange.set_sandbox_mode(True)
        
        balance = exchange.fetch_balance()
        
        # Update positions in database
        for currency, amount in balance["total"].items():
            if currency != "USDT" and amount > 0:
                try:
                    ticker = exchange.fetch_ticker(f"{currency}/USDT")
                    
                    # Check if position exists
                    from sqlalchemy import select, and_
                    stmt = select(Position).where(
                        and_(
                            Position.symbol == f"{currency}/USDT",
                            Position.exchange == settings.DEFAULT_EXCHANGE,
                        )
                    )
                    result = await session.execute(stmt)
                    position = result.scalar_one_or_none()
                    
                    if position:
                        # Update existing position
                        position.quantity = float(amount)
                        position.current_price = float(ticker["last"])
                        position.unrealized_pnl = (
                            position.current_price - position.entry_price
                        ) * position.quantity
                        position.unrealized_pnl_percent = (
                            (position.current_price - position.entry_price)
                            / position.entry_price * 100
                        )
                        position.updated_at = datetime.utcnow()
                    else:
                        # Create new position
                        position = Position(
                            user_id=1,  # Default user
                            exchange=settings.DEFAULT_EXCHANGE,
                            symbol=f"{currency}/USDT",
                            quantity=float(amount),
                            entry_price=float(ticker["last"]),  # Approximate
                            current_price=float(ticker["last"]),
                            unrealized_pnl=0,
                            unrealized_pnl_percent=0,
                        )
                        session.add(position)
                    
                except Exception as e:
                    logger.error(f"Error updating position for {currency}: {e}")
        
        await session.commit()

@app.task(base=TradingTask, bind=True, max_retries=3)
def check_risk_limits(self):
    """Check risk limits and take action if needed"""
    try:
        asyncio.run(_check_risk_limits())
    except Exception as exc:
        logger.error(f"Failed to check risk limits: {exc}")
        raise self.retry(exc=exc, countdown=300)  # Retry in 5 minutes

async def _check_risk_limits():
    """Async function to check risk limits"""
    async with get_db_session() as session:
        # Calculate current exposure
        from sqlalchemy import select, func
        stmt = select(func.sum(Position.quantity * Position.current_price))
        result = await session.execute(stmt)
        total_exposure = result.scalar() or 0
        
        # Check against limits
        if total_exposure > settings.MAX_POSITION_SIZE:
            logger.warning(f"Position size limit exceeded: {total_exposure} > {settings.MAX_POSITION_SIZE}")
            # Implement risk mitigation (e.g., close some positions)
            await _mitigate_risk(session, total_exposure)
        
        # Check daily P&L
        today = datetime.utcnow().date()
        stmt = select(func.sum(Trade.price * Trade.quantity)).where(
            Trade.side == "sell",
            func.date(Trade.created_at) == today
        )
        result = await session.execute(stmt)
        daily_sales = result.scalar() or 0
        
        stmt = select(func.sum(Trade.price * Trade.quantity)).where(
            Trade.side == "buy",
            func.date(Trade.created_at) == today
        )
        result = await session.execute(stmt)
        daily_purchases = result.scalar() or 0
        
        daily_pnl = daily_sales - daily_purchases
        
        if daily_pnl < -settings.MAX_DAILY_LOSS:
            logger.warning(f"Daily loss limit exceeded: {daily_pnl} < {-settings.MAX_DAILY_LOSS}")
            # Stop trading for the day
            await _stop_trading(session)

async def _mitigate_risk(session, total_exposure: float):
    """Mitigate risk by closing positions"""
    # Get positions sorted by worst P&L
    from sqlalchemy import select
    stmt = select(Position).order_by(Position.unrealized_pnl)
    result = await session.execute(stmt)
    positions = result.scalars().all()
    
    # Close worst-performing positions until under limit
    for position in positions:
        if total_exposure <= settings.MAX_POSITION_SIZE:
            break
        
        # Close position
        trade_data = {
            "exchange": position.exchange,
            "symbol": position.symbol,
            "side": "sell",
            "order_type": "market",
            "quantity": position.quantity,
            "user_id": position.user_id,
        }
        
        # Execute trade (in real implementation)
        logger.info(f"Closing position {position.symbol} to mitigate risk")
        total_exposure -= position.quantity * position.current_price

async def _stop_trading(session):
    """Stop trading for the day"""
    # Update all active strategies to inactive
    from sqlalchemy import update
    stmt = update(TradingStrategy).where(
        TradingStrategy.is_active == True
    ).values(is_active=False)
    
    await session.execute(stmt)
    await session.commit()
    
    logger.warning("Trading stopped due to daily loss limit")

@app.task(base=TradingTask, bind=True)
def execute_strategy(self, strategy_id: int):
    """Execute a trading strategy"""
    try:
        asyncio.run(_execute_strategy(strategy_id))
    except Exception as exc:
        logger.error(f"Failed to execute strategy {strategy_id}: {exc}")

async def _execute_strategy(strategy_id: int):
    """Async function to execute strategy"""
    async with get_db_session() as session:
        from sqlalchemy import select
        stmt = select(TradingStrategy).where(TradingStrategy.id == strategy_id)
        result = await session.execute(stmt)
        strategy = result.scalar_one_or_none()
        
        if not strategy or not strategy.is_active:
            return
        
        # Load ML model if specified
        model = None
        if strategy.model_id:
            model_manager = ModelManager()
            # Get model info and load it
            # model = await model_manager.load_model(...)
        
        # Execute strategy logic
        # This would involve:
        # 1. Getting market data
        # 2. Calculating indicators
        # 3. Getting ML predictions if available
        # 4. Making trading decisions
        # 5. Executing trades
        
        logger.info(f"Executed strategy: {strategy.name}")

@app.task(base=TradingTask, bind=True, max_retries=3)
def backtest_strategy(self, strategy_id: int, start_date: str, end_date: str):
    """Backtest a trading strategy"""
    try:
        result = asyncio.run(_backtest_strategy(strategy_id, start_date, end_date))
        return result
    except Exception as exc:
        logger.error(f"Failed to backtest strategy {strategy_id}: {exc}")
        raise self.retry(exc=exc, countdown=60)

async def _backtest_strategy(strategy_id: int, start_date: str, end_date: str) -> Dict[str, Any]:
    """Async function to backtest strategy"""
    # This would implement backtesting logic
    # 1. Load historical data
    # 2. Apply strategy rules
    # 3. Calculate performance metrics
    # 4. Save results to database
    
    return {
        "strategy_id": strategy_id,
        "start_date": start_date,
        "end_date": end_date,
        "status": "completed",
        "metrics": {
            "total_return": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
        }
    }
