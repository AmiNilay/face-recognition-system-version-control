"""
Uvicorn server launcher.
Module: src/api/server.py
"""

from src.utils import format_ist_timestamp


def start_server(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """
    Launch the FastAPI Uvicorn ASGI server.
    
    Args:
        host (str): Listening network interface (defaults to 0.0.0.0).
        port (int): Listening TCP port (defaults to 8000).
        reload (bool): Enable auto-reload on code change (development mode).
    """
    import uvicorn
    from src.api.auth import ApiKeyAuth, announce_key
    message, new_key = announce_key(ApiKeyAuth())
    print("=" * 65)
    print("       BIOMETRIC FACE RECOGNITION EDGE API MICROSERVICE")
    print(f"       Listening on: http://{host}:{port}")
    print(f"       Swagger UI:   http://{host}:{port}/docs")
    print(f"       ReDoc UI:     http://{host}:{port}/redoc")
    print(f"       Timestamp:    {format_ist_timestamp()}")
    print(f"       Auth:         {message}")
    if new_key:
        print(f"       API key:      {new_key}   (shown once; send as X-API-Key)")
    print("=" * 65)
    uvicorn.run("src.api:app", host=host, port=port, reload=reload)
