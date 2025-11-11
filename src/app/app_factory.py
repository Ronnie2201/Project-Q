from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from src.utils.logging_config import get_logger
from src.api import data_router, alpha_router, strategy_router, execution_router, risk_router, monitoring_router

logger = get_logger("app_factory")


def create_app(config: dict) -> FastAPI:
    app = FastAPI(title="Trading Platform API", version=config.get("version", "0.1.0"))
    # Middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Exception handlers
    @app.exception_handler(400)
    async def bad_request_handler(request: Request, exc):
        logger.error("400 error: %s", exc)
        return JSONResponse(status_code=400, content={"detail": "Bad Request"})

    @app.exception_handler(404)
    async def not_found_handler(request: Request, exc):
        logger.error("404 error: %s", exc)
        return JSONResponse(status_code=404, content={"detail": "Not Found"})

    @app.exception_handler(500)
    async def internal_error_handler(request: Request, exc):
        logger.exception("500 error: %s", exc)
        return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})

    # Register routers
    app.include_router(data_router.router, prefix="/api/data")
    app.include_router(alpha_router.router, prefix="/api/alpha")
    app.include_router(strategy_router.router, prefix="/api/strategy")
    app.include_router(execution_router.router, prefix="/api/execution")
    app.include_router(risk_router.router, prefix="/api/risk")
    app.include_router(monitoring_router.router, prefix="/api/monitoring")

    return app
