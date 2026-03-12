# Create tasks/notifications.py
"""
Notification tasks
"""

from celery import Task
from loguru import logger
from datetime import datetime, timedelta
import asyncio
from typing import List, Dict, Any, Optional
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import json

from config import settings
from models import Notification, Trade, Position, get_db_session

class NotificationTask(Task):
    """Base notification task with error handling"""
    
    def on_failure(self, exc, task_id, args, kwargs, einfo):
        logger.error(f"Notification task {task_id} failed: {exc}")
        super().on_failure(exc, task_id, args, kwargs, einfo)

from celery_app import app

@app.task(base=NotificationTask, bind=True, max_retries=3)
def send_email_notification(
    self,
    to_email: str,
    subject: str,
    body: str,
    html_body: Optional[str] = None,
):
    """Send email notification"""
    try:
        result = _send_email(to_email, subject, body, html_body)
        return result
    except Exception as exc:
        logger.error(f"Failed to send email: {exc}")
        raise self.retry(exc=exc, countdown=300)  # Retry in 5 minutes

def _send_email(
    to_email: str,
    subject: str,
    body: str,
    html_body: Optional[str] = None,
) -> Dict[str, Any]:
    """Send email using SMTP"""
    if not settings.SMTP_USER or not settings.SMTP_PASSWORD:
        logger.warning("Email credentials not configured")
        return {"sent": False, "error": "Email not configured"}
    
    try:
        msg = MIMEMultipart('alternative')
        msg['Subject'] = subject
        msg['From'] = settings.EMAIL_FROM
        msg['To'] = to_email
        
        # Attach plain text
        part1 = MIMEText(body, 'plain')
        msg.attach(part1)
        
        # Attach HTML if provided
        if html_body:
            part2 = MIMEText(html_body, 'html')
            msg.attach(part2)
        
        # Send email
        with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT) as server:
            server.starttls()
            server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
            server.send_message(msg)
        
        logger.info(f"Email sent to {to_email}: {subject}")
        
        return {
            "sent": True,
            "to": to_email,
            "subject": subject,
        }
        
    except Exception as e:
        logger.error(f"Error sending email: {e}")
        raise

@app.task(base=NotificationTask, bind=True)
def send_trade_notification(self, trade_id: int):
    """Send notification for a trade"""
    try:
        asyncio.run(_send_trade_notification(trade_id))
    except Exception as exc:
        logger.error(f"Failed to send trade notification: {exc}")

async def _send_trade_notification(trade_id: int):
    """Async function to send trade notification"""
    async with get_db_session() as session:
        from sqlalchemy import select
        stmt = select(Trade).where(Trade.id == trade_id)
        result = await session.execute(stmt)
        trade = result.scalar_one_or_none()
        
        if not trade:
            return
        
        # Create notification in database
        notification = Notification(
            user_id=trade.user_id,
            type="trade",
            title=f"Trade {trade.status.title()}: {trade.symbol}",
            message=f"Trade {trade.side.upper()} {trade.quantity} {trade.symbol} at ${trade.price:.2f}",
            data={
                "trade_id": trade.id,
                "symbol": trade.symbol,
                "side": trade.side,
                "quantity": trade.quantity,
                "price": trade.price,
                "status": trade.status,
            },
        )
        session.add(notification)
        
        # Send email if enabled
        if settings.ENABLE_EMAIL_NOTIFICATIONS:
            # Get user email (in real app, would query User table)
            user_email = "user@example.com"  # Placeholder
            
            subject = f"Trade {trade.status.title()}: {trade.symbol}"
            body = f"""
            Trade Notification
            
            Symbol: {trade.symbol}
            Side: {trade.side.upper()}
            Quantity: {trade.quantity}
            Price: ${trade.price:.2f}
            Status: {trade.status}
            Time: {trade.created_at}
            
            Exchange: {trade.exchange}
            Order ID: {trade.exchange_order_id}
            """
            
            html_body = f"""
            <h2>Trade {trade.status.title()}</h2>
            <table>
                <tr><td><b>Symbol:</b></td><td>{trade.symbol}</td></tr>
                <tr><td><b>Side:</b></td><td>{trade.side.upper()}</td></tr>
                <tr><td><b>Quantity:</b></td><td>{trade.quantity}</td></tr>
                <tr><td><b>Price:</b></td><td>${trade.price:.2f}</td></tr>
                <tr><td><b>Status:</b></td><td>{trade.status}</td></tr>
                <tr><td><b>Time:</b></td><td>{trade.created_at}</td></tr>
                <tr><td><b>Exchange:</b></td><td>{trade.exchange}</td></tr>
                <tr><td><b>Order ID:</b></td><td>{trade.exchange_order_id}</td></tr>
            </table>
            """
            
            # Send email in background
            send_email_notification.delay(
                to_email=user_email,
                subject=subject,
                body=body,
                html_body=html_body,
            )
        
        await session.commit()

@app.task(base=NotificationTask, bind=True)
def send_alert_notification(
    self,
    user_id: int,
    alert_type: str,
    message: str,
    data: Optional[Dict[str, Any]] = None,
):
    """Send alert notification"""
    try:
        asyncio.run(_send_alert_notification(user_id, alert_type, message, data))
    except Exception as exc:
        logger.error(f"Failed to send alert notification: {exc}")

async def _send_alert_notification(
    user_id: int,
    alert_type: str,
    message: str,
    data: Optional[Dict[str, Any]] = None,
):
    """Async function to send alert notification"""
    async with get_db_session() as session:
        notification = Notification(
            user_id=user_id,
            type="alert",
            title=f"Alert: {alert_type.replace('_', ' ').title()}",
            message=message,
            data=data or {},
        )
        session.add(notification)
        await session.commit()

@app.task(base=NotificationTask, bind=True)
def send_daily_report(self):
    """Send daily trading report"""
    try:
        asyncio.run(_send_daily_report())
    except Exception as exc:
        logger.error(f"Failed to send daily report: {exc}")

async def _send_daily_report():
    """Async function to send daily report"""
    async with get_db_session() as session:
        from sqlalchemy import select, func
        today = datetime.utcnow().date()
        yesterday = today - timedelta(days=1)
        
        # Get daily stats
        stmt = select(
            func.count(Trade.id).label('total_trades'),
            func.sum(Trade.quantity * Trade.price).label('total_volume'),
            func.sum(
                case(
                    (Trade.side == 'sell', Trade.quantity * Trade.price),
                    else_=-(Trade.quantity * Trade.price)
                )
            ).label('daily_pnl'),
        ).where(
            func.date(Trade.created_at) == yesterday
        )
        
        result = await session.execute(stmt)
        stats = result.fetchone()
        
        # Get positions
        stmt = select(Position).where(Position.updated_at >= yesterday)
        result = await session.execute(stmt)
        positions = result.scalars().all()
        
        # Generate report
        report = {
            "date": yesterday.isoformat(),
            "total_trades": stats.total_trades or 0,
            "total_volume": stats.total_volume or 0,
            "daily_pnl": stats.daily_pnl or 0,
            "position_count": len(positions),
            "positions": [
                {
                    "symbol": p.symbol,
                    "quantity": p.quantity,
                    "entry_price": p.entry_price,
                    "current_price": p.current_price,
                    "unrealized_pnl": p.unrealized_pnl,
                    "unrealized_pnl_percent": p.unrealized_pnl_percent,
                }
                for p in positions
            ],
        }
        
        # Send email to admin
        if settings.ENABLE_EMAIL_NOTIFICATIONS and settings.SMTP_USER:
            subject = f"Daily Trading Report - {yesterday}"
            
            # Create text report
            body = f"""
            Daily Trading Report - {yesterday}
            
            Summary:
            - Total Trades: {report['total_trades']}
            - Total Volume: ${report['total_volume']:,.2f}
            - Daily P&L: ${report['daily_pnl']:,.2f}
            - Open Positions: {report['position_count']}
            
            Positions:
            """
            
            for pos in report['positions']:
                body += f"""
            - {pos['symbol']}:
              Quantity: {pos['quantity']}
              Entry: ${pos['entry_price']:.2f}
              Current: ${pos['current_price']:.2f}
              P&L: ${pos['unrealized_pnl']:.2f} ({pos['unrealized_pnl_percent']:.2f}%)
                """
            
            # Create HTML report
            html_body = f"""
            <h1>Daily Trading Report - {yesterday}</h1>
            
            <h2>Summary</h2>
            <table border="1" cellpadding="5" cellspacing="0">
                <tr>
                    <th>Total Trades</th>
                    <th>Total Volume</th>
                    <th>Daily P&L</th>
                    <th>Open Positions</th>
                </tr>
                <tr>
                    <td>{report['total_trades']}</td>
                    <td>${report['total_volume']:,.2f}</td>
                    <td>${report['daily_pnl']:,.2f}</td>
                    <td>{report['position_count']}</td>
                </tr>
            </table>
            
            <h2>Positions</h2>
            <table border="1" cellpadding="5" cellspacing="0">
                <tr>
                    <th>Symbol</th>
                    <th>Quantity</th>
                    <th>Entry Price</th>
                    <th>Current Price</th>
                    <th>Unrealized P&L</th>
                    <th>P&L %</th>
                </tr>
            """
            
            for pos in report['positions']:
                pnl_class = "positive" if pos['unrealized_pnl'] >= 0 else "negative"
                html_body += f"""
                <tr>
                    <td>{pos['symbol']}</td>
                    <td>{pos['quantity']}</td>
                    <td>${pos['entry_price']:.2f}</td>
                    <td>${pos['current_price']:.2f}</td>
                    <td class="{pnl_class}">${pos['unrealized_pnl']:.2f}</td>
                    <td class="{pnl_class}">{pos['unrealized_pnl_percent']:.2f}%</td>
                </tr>
                """
            
            html_body += "</table>"
            
            # Add CSS
            html_body = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <style>
                    .positive {{ color: green; }}
                    .negative {{ color: red; }}
                    table {{ border-collapse: collapse; margin: 10px 0; }}
                    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                    th {{ background-color: #f2f2f2; }}
                </style>
            </head>
            <body>
            {html_body}
            </body>
            </html>
            """
            
            # Send to admin (configure admin email in settings)
            admin_email = settings.SMTP_USER  # Or configure separate admin email
            
            send_email_notification.delay(
                to_email=admin_email,
                subject=subject,
                body=body,
                html_body=html_body,
            )
        
        # Save report as notification for users
        notification = Notification(
            user_id=1,  # Admin user
            type="system",
            title=f"Daily Report - {yesterday}",
            message=f"Daily trading report generated",
            data=report,
        )
        session.add(notification)
        await session.commit()

@app.task(base=NotificationTask, bind=True)
def send_risk_alert(self, alert_data: Dict[str, Any]):
    """Send risk alert notification"""
    try:
        asyncio.run(_send_risk_alert(alert_data))
    except Exception as exc:
        logger.error(f"Failed to send risk alert: {exc}")

async def _send_risk_alert(alert_data: Dict[str, Any]):
    """Async function to send risk alert"""
    async with get_db_session() as session:
        alert_type = alert_data.get("type", "risk")
        message = alert_data.get("message", "Risk threshold exceeded")
        severity = alert_data.get("severity", "high")
        
        notification = Notification(
            user_id=1,  # Admin user
            type="alert",
            title=f"Risk Alert: {severity.upper()}",
            message=message,
            data=alert_data,
        )
        session.add(notification)
        
        # Send immediate email for high severity alerts
        if severity == "high" and settings.ENABLE_EMAIL_NOTIFICATIONS:
            subject = f"URGENT: Risk Alert - {severity.upper()}"
            body = f"""
            RISK ALERT - {severity.upper()}
            
            {message}
            
            Details:
            {json.dumps(alert_data, indent=2)}
            
            Time: {datetime.utcnow()}
            """
            
            admin_email = settings.SMTP_USER
            send_email_notification.delay(
                to_email=admin_email,
                subject=subject,
                body=body,
            )
        
        await session.commit()

@app.task(base=NotificationTask, bind=True)
def cleanup_old_notifications(self, days_to_keep: int = 30):
    """Clean up old notifications"""
    try:
        result = asyncio.run(_cleanup_old_notifications(days_to_keep))
        return result
    except Exception as exc:
        logger.error(f"Failed to cleanup old notifications: {exc}")

async def _cleanup_old_notifications(days_to_keep: int = 30) -> Dict[str, Any]:
    """Async function to cleanup old notifications"""
    async with get_db_session() as session:
        cutoff_date = datetime.utcnow() - timedelta(days=days_to_keep)
        
        from sqlalchemy import delete
        stmt = delete(Notification).where(
            Notification.created_at < cutoff_date,
            Notification.is_read == True,  # Only delete read notifications
        )
        
        result = await session.execute(stmt)
        deleted = result.rowcount
        
        await session.commit()
        
        return {
            "deleted": deleted,
            "days_to_keep": days_to_keep,
            "cutoff_date": cutoff_date.isoformat(),
        }
