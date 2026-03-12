#!/usr/bin/env python3
"""
Database initialization script
"""
import asyncio
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy.sql import text
import asyncpg
import psycopg2
from tenacity import retry, stop_after_attempt, wait_fixed

from config import settings

async def check_database_exists():
    """Check if database exists"""
    if not settings.database_url:
        print("❌ DATABASE_URL not configured in settings")
        return False
    
    try:
        # Parse database URL to get connection parameters
        # Assuming PostgreSQL URL format: postgresql://user:pass@host:port/dbname
        from urllib.parse import urlparse
        parsed = urlparse(settings.database_url)
        
        # Extract components
        dbname = parsed.path[1:] if parsed.path.startswith('/') else parsed.path
        user = parsed.username
        password = parsed.password
        host = parsed.hostname
        port = parsed.port or 5432
        
        # Try to connect to check if database exists
        conn = psycopg2.connect(
            host=host,
            port=port,
            user=user,
            password=password,
            dbname=dbname
        )
        conn.close()
        
        print(f"✅ Database '{dbname}' exists and is accessible")
        return True
        
    except psycopg2.OperationalError as e:
        print(f"❌ Database connection failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Error checking database: {e}")
        return False

@retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
async def create_tables():
    """Create database tables using Alembic"""
    try:
        print("🔨 Creating database tables...")
        
        # Run Alembic migrations
        import subprocess
        result = subprocess.run(
            ["alembic", "upgrade", "head"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✅ Database tables created successfully")
            return True
        else:
            print(f"❌ Failed to create tables: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Error creating tables: {e}")
        return False

async def create_initial_data():
    """Create initial data (if needed)"""
    try:
        if not settings.database_url:
            print("⚠️  Skipping initial data creation: No database configured")
            return
        
        engine = create_async_engine(settings.database_url.replace('postgresql://', 'postgresql+asyncpg://'))
        async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        
        async with async_session() as session:
            # Example: Create initial API keys for testing
            if settings.is_development:
                print("📝 Creating initial development data...")
                
                # Check if we already have data
                result = await session.execute(text("SELECT COUNT(*) FROM api_keys"))
                count = result.scalar()
                
                if count == 0:
                    # Insert test API key
                    import hashlib
                    import secrets
                    
                    test_api_key = "test_api_key_" + secrets.token_hex(8)
                    test_secret = "test_secret_" + secrets.token_hex(16)
                    secret_hash = hashlib.sha256(test_secret.encode()).hexdigest()
                    
                    await session.execute(text("""
                        INSERT INTO api_keys (id, user_id, api_key, api_secret_hash, name, permissions, is_active, created_at)
                        VALUES (:id, :user_id, :api_key, :secret_hash, :name, :permissions, :is_active, NOW())
                    """), {
                        "id": secrets.token_hex(8),
                        "user_id": "test_user_1",
                        "api_key": test_api_key,
                        "secret_hash": secret_hash,
                        "name": "Test API Key",
                        "permissions": ["trading:read", "trading:write"],
                        "is_active": True
                    })
                    
                    print(f"✅ Created test API key: {test_api_key}")
                    print(f"🔑 Test secret: {test_secret}")
                    print("⚠️  IMPORTANT: Save these credentials for testing")
                
                await session.commit()
        
        await engine.dispose()
        print("✅ Initial data creation complete")
        
    except Exception as e:
        print(f"❌ Error creating initial data: {e}")

async def test_database_connection():
    """Test database connection with a simple query"""
    try:
        if not settings.database_url:
            print("⚠️  Skipping database test: No database configured")
            return True
        
        engine = create_async_engine(
            settings.database_url.replace('postgresql://', 'postgresql+asyncpg://'),
            echo=False
        )
        
        async with engine.connect() as conn:
            result = await conn.execute(text("SELECT version()"))
            version = result.scalar()
            print(f"✅ Database connected: {version}")
            
            # Test with a simple query
            result = await conn.execute(text("SELECT 1"))
            test = result.scalar()
            if test == 1:
                print("✅ Database query test successful")
        
        await engine.dispose()
        return True
        
    except Exception as e:
        print(f"❌ Database test failed: {e}")
        return False

async def main():
    """Main initialization function"""
    print(f"🚀 Starting database initialization for {settings.app_name}")
    print(f"📊 Environment: {settings.app_env}")
    
    # Check if database is configured
    if not settings.database_url:
        print("⚠️  No database configured. Skipping database initialization.")
        print("💡 Set DATABASE_URL environment variable to enable database features.")
        return
    
    # Step 1: Check database connection
    print("\n1️⃣  Checking database connection...")
    db_exists = await check_database_exists()
    
    if not db_exists:
        print("❌ Please create the database manually or check your connection settings.")
        print(f"💡 Database URL: {settings.database_url}")
        return
    
    # Step 2: Test connection
    print("\n2️⃣  Testing database connection...")
    connection_ok = await test_database_connection()
    
    if not connection_ok:
        print("❌ Database connection test failed")
        return
    
    # Step 3: Create tables
    print("\n3️⃣  Setting up database schema...")
    tables_created = await create_tables()
    
    if not tables_created:
        print("❌ Failed to create tables")
        return
    
    # Step 4: Create initial data (development only)
    if settings.is_development:
        print("\n4️⃣  Creating initial data (development only)...")
        await create_initial_data()
    
    print("\n🎉 Database initialization complete!")
    print("\n📋 Next steps:")
    print("   1. Start the application: docker-compose up -d")
    print("   2. Access API documentation: http://localhost:8000/docs")
    print("   3. Test the endpoints with the provided test credentials")

if __name__ == "__main__":
    asyncio.run(main())
