"""
Script to start the API server
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import uvicorn
from src.utils.config import load_config, setup_logging

if __name__ == "__main__":
    setup_logging("api_server")
    
    config = load_config()
    inference_config = config.get('inference', {})
    
    host = inference_config.get('host', '0.0.0.0')
    port = inference_config.get('port', 8000)
    
    print(f"Starting API server at http://{host}:{port}")
    print(f"Swagger UI: http://{host}:{port}/docs")
    
    uvicorn.run(
        "src.inference.api:app",
        host=host,
        port=port,
        reload=True
    )
