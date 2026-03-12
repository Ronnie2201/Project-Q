# Create tasks/data.py
"""
Data collection and processing tasks
"""

from celery import Task
from loguru import logger
from datetime import datetime, timedelta
import asyncio
import ccxt
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
import json
import pandas_ta as ta

from config import settings, get_exchange_config
from models import MarketData, get_db_session

class DataTask(Task):
    """Base data task with error handling"""
    
    def on_failure(self, exc, task_id, args, kwargs, einfo):
        logger.error(f"Data task {task_id} failed: {exc}")
        super().on_failure(exc, task_id, args, kwargs, einfo)

from celery_app import app

@app.task(base=DataTask, bind=True, max_retries=3)
def collect_market_data(self, symbols: Optional[List[str]] = None, timeframe: str = "1h"):
    """Collect market data from exchanges"""
    try:
        result = asyncio.run(_collect_market_data(symbols, timeframe))
        return result
    except Exception as exc:
        logger.error(f"Failed to collect market data: {exc}")
        raise self.retry(exc=exc, countdown=300)  # Retry in 5 minutes

async def _collect_market_data(
    symbols: Optional[List[str]] = None,
    timeframe: str = "1h"
) -> Dict[str, Any]:
    """Async function to collect market data"""
    async with get_db_session() as session:
        exchange_config = get_exchange_config()
        exchange = ccxt.binance(exchange_config)
        
        if settings.TRADING_MODE == "paper":
            exchange.set_sandbox_mode(True)
        
        # Get symbols to collect
        if not symbols:
            # Get popular trading pairs
            markets = exchange.load_markets()
            symbols = [
                symbol for symbol in markets.keys()
                if symbol.endswith('/USDT') and markets[symbol]['active']
            ][:20]  # Limit to 20 symbols
        
        collected = 0
        
        for symbol in symbols:
            try:
                # Fetch OHLCV data
                ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=100)
                
                for candle in ohlcv:
                    timestamp = datetime.fromtimestamp(candle[0] / 1000)
                    
                    # Check if data already exists
                    from sqlalchemy import select, and_
                    stmt = select(MarketData).where(
                        and_(
                            MarketData.exchange == settings.DEFAULT_EXCHANGE,
                            MarketData.symbol == symbol,
                            MarketData.timeframe == timeframe,
                            MarketData.timestamp == timestamp,
                        )
                    )
                    result = await session.execute(stmt)
                    existing = result.scalar_one_or_none()
                    
                    if not existing:
                        # Save new data
                        market_data = MarketData(
                            exchange=settings.DEFAULT_EXCHANGE,
                            symbol=symbol,
                            timeframe=timeframe,
                            timestamp=timestamp,
                            open=float(candle[1]),
                            high=float(candle[2]),
                            low=float(candle[3]),
                            close=float(candle[4]),
                            volume=float(candle[5]),
                        )
                        session.add(market_data)
                        collected += 1
                
                logger.info(f"Collected data for {symbol}")
                
            except Exception as e:
                logger.error(f"Error collecting data for {symbol}: {e}")
        
        await session.commit()
        
        return {
            "collected": collected,
            "symbols": symbols,
            "timeframe": timeframe,
            "timestamp": datetime.utcnow().isoformat(),
        }

@app.task(base=DataTask, bind=True)
def update_technical_indicators(self):
    """Update technical indicators for market data"""
    try:
        asyncio.run(_update_technical_indicators())
    except Exception as exc:
        logger.error(f"Failed to update technical indicators: {exc}")

async def _update_technical_indicators():
    """Async function to update technical indicators"""
    async with get_db_session() as session:
        # Get symbols with recent data
        from sqlalchemy import select, distinct
        stmt = select(distinct(MarketData.symbol)).where(
            MarketData.timestamp >= datetime.utcnow() - timedelta(days=7)
        )
        result = await session.execute(stmt)
        symbols = [row[0] for row in result.fetchall()]
        
        updated = 0
        
        for symbol in symbols:
            try:
                # Get recent data for symbol
                stmt = select(MarketData).where(
                    MarketData.symbol == symbol,
                    MarketData.indicators == None,  # Only update rows without indicators
                ).order_by(MarketData.timestamp).limit(500)
                
                result = await session.execute(stmt)
                market_data_list = result.scalars().all()
                
                if not market_data_list:
                    continue
                
                # Convert to DataFrame
                data = []
                for md in market_data_list:
                    data.append({
                        "id": md.id,
                        "timestamp": md.timestamp,
                        "open": md.open,
                        "high": md.high,
                        "low": md.low,
                        "close": md.close,
                        "volume": md.volume,
                    })
                
                df = pd.DataFrame(data).set_index("timestamp").sort_index()
                
                # Calculate indicators
                # RSI
                df['rsi'] = ta.rsi(df['close'], length=14)
                
                # MACD
                macd = ta.macd(df['close'])
                df['macd'] = macd['MACD_12_26_9']
                df['macd_signal'] = macd['MACDs_12_26_9']
                df['macd_hist'] = macd['MACDh_12_26_9']
                
                # Bollinger Bands
                bb = ta.bbands(df['close'], length=20)
                df['bb_upper'] = bb['BBU_20_2.0']
                df['bb_middle'] = bb['BBM_20_2.0']
                df['bb_lower'] = bb['BBL_20_2.0']
                df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
                
                # Moving Averages
                df['sma_20'] = ta.sma(df['close'], length=20)
                df['sma_50'] = ta.sma(df['close'], length=50)
                df['ema_12'] = ta.ema(df['close'], length=12)
                df['ema_26'] = ta.ema(df['close'], length=26)
                
                # Volume indicators
                df['volume_sma'] = ta.sma(df['volume'], length=20)
                df['volume_ratio'] = df['volume'] / df['volume_sma']
                
                # Update database
                for _, row in df.iterrows():
                    # Find the original MarketData object
                    for md in market_data_list:
                        if md.timestamp == _.to_pydatetime():
                            # Prepare indicators JSON
                            indicators = {
                                "rsi": float(row['rsi']) if not pd.isna(row['rsi']) else None,
                                "macd": float(row['macd']) if not pd.isna(row['macd']) else None,
                                "macd_signal": float(row['macd_signal']) if not pd.isna(row['macd_signal']) else None,
                                "macd_hist": float(row['macd_hist']) if not pd.isna(row['macd_hist']) else None,
                                "bb_upper": float(row['bb_upper']) if not pd.isna(row['bb_upper']) else None,
                                "bb_middle": float(row['bb_middle']) if not pd.isna(row['bb_middle']) else None,
                                "bb_lower": float(row['bb_lower']) if not pd.isna(row['bb_lower']) else None,
                                "bb_width": float(row['bb_width']) if not pd.isna(row['bb_width']) else None,
                                "sma_20": float(row['sma_20']) if not pd.isna(row['sma_20']) else None,
                                "sma_50": float(row['sma_50']) if not pd.isna(row['sma_50']) else None,
                                "ema_12": float(row['ema_12']) if not pd.isna(row['ema_12']) else None,
                                "ema_26": float(row['ema_26']) if not pd.isna(row['ema_26']) else None,
                                "volume_sma": float(row['volume_sma']) if not pd.isna(row['volume_sma']) else None,
                                "volume_ratio": float(row['volume_ratio']) if not pd.isna(row['volume_ratio']) else None,
                            }
                            
                            # Remove None values
                            indicators = {k: v for k, v in indicators.items() if v is not None}
                            
                            md.indicators = json.dumps(indicators)
                            updated += 1
                            break
                
                logger.info(f"Updated indicators for {symbol}: {len(market_data_list)} rows")
                
            except Exception as e:
                logger.error(f"Error updating indicators for {symbol}: {e}")
        
        await session.commit()
        
        return {
            "updated": updated,
            "symbols_processed": len(symbols),
            "timestamp": datetime.utcnow().isoformat(),
        }

@app.task(base=DataTask, bind=True)
def cleanup_old_data(self, days_to_keep: int = 30):
    """Clean up old market data"""
    try:
        result = asyncio.run(_cleanup_old_data(days_to_keep))
        return result
    except Exception as exc:
        logger.error(f"Failed to cleanup old data: {exc}")

async def _cleanup_old_data(days_to_keep: int = 30) -> Dict[str, Any]:
    """Async function to cleanup old data"""
    async with get_db_session() as session:
        cutoff_date = datetime.utcnow() - timedelta(days=days_to_keep)
        
        from sqlalchemy import delete
        stmt = delete(MarketData).where(
            MarketData.timestamp < cutoff_date
        )
        
        result = await session.execute(stmt)
        deleted = result.rowcount
        
        await session.commit()
        
        return {
            "deleted": deleted,
            "days_to_keep": days_to_keep,
            "cutoff_date": cutoff_date.isoformat(),
        }

@app.task(base=DataTask, bind=True, max_retries=3)
def backup_database(self):
    """Backup database"""
    try:
        result = asyncio.run(_backup_database())
        return result
    except Exception as exc:
        logger.error(f"Failed to backup database: {exc}")
        raise self.retry(exc=exc, countdown=3600)  # Retry in 1 hour

async def _backup_database() -> Dict[str, Any]:
    """Async function to backup database"""
    # This would implement database backup logic
    # For PostgreSQL, could use pg_dump
    # For SQLite, could copy the file
    
    backup_dir = "/app/backups"
    import os
    os.makedirs(backup_dir, exist_ok=True)
    
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    backup_file = os.path.join(backup_dir, f"backup_{timestamp}.sql")
    
    # Simple implementation for SQLite
    if str(settings.DATABASE_URL).startswith("sqlite"):
        import shutil
        db_file = str(settings.DATABASE_URL).replace("sqlite:///", "")
        shutil.copy2(db_file, backup_file)
    
    return {
        "backup_file": backup_file,
        "timestamp": timestamp,
        "size": os.path.getsize(backup_file) if os.path.exists(backup_file) else 0,
    }

@app.task(base=DataTask, bind=True)
def validate_data_quality(self):
    """Validate data quality"""
    try:
        result = asyncio.run(_validate_data_quality())
        return result
    except Exception as exc:
        logger.error(f"Failed to validate data quality: {exc}")

async def _validate_data_quality() -> Dict[str, Any]:
    """Async function to validate data quality"""
    async with get_db_session() as session:
        from sqlalchemy import select, func
        
        # Check for missing data
        stmt = select(
            MarketData.symbol,
            func.count(MarketData.id).label('total'),
            func.min(MarketData.timestamp).label('first'),
            func.max(MarketData.timestamp).label('last'),
        ).group_by(MarketData.symbol)
        
        result = await session.execute(stmt)
        symbol_stats = result.fetchall()
        
        issues = []
        
        for symbol, total, first, last in symbol_stats:
            # Check for gaps in data
            expected_hours = (last - first).total_seconds() / 3600
            if expected_hours > 0:
                completeness = total / expected_hours
                if completeness < 0.9:  # Less than 90% complete
                    issues.append({
                        "symbol": symbol,
                        "issue": "incomplete_data",
                        "completeness": completeness,
                        "total": total,
                        "expected": expected_hours,
                    })
            
            # Check for outliers in price
            stmt = select(
                func.avg(MarketData.close).label('avg_price'),
                func.stddev(MarketData.close).label('std_price'),
            ).where(MarketData.symbol == symbol)
            
            result = await session.execute(stmt)
            stats = result.fetchone()
            
            if stats and stats.std_price:
                # Check for prices outside 3 standard deviations
                stmt = select(MarketData).where(
                    MarketData.symbol == symbol,
                    MarketData.close > stats.avg_price + 3 * stats.std_price,
                ).limit(5)
                
                result = await session.execute(stmt)
                outliers = result.scalars().all()
                
                if outliers:
                    issues.append({
                        "symbol": symbol,
                        "issue": "price_outliers",
                        "count": len(outliers),
                        "outliers": [
                            {
                                "timestamp": o.timestamp.isoformat(),
                                "price": o.close,
                            }
                            for o in outliers[:3]  # Limit to first 3
                        ],
                    })
        
        return {
            "checked_symbols": len(symbol_stats),
            "issues_found": len(issues),
            "issues": issues,
            "timestamp": datetime.utcnow().isoformat(),
        }
