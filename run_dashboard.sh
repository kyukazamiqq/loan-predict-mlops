#!/bin/bash
echo "Starting Streamlit Dashboard..."
echo ""
echo "Make sure:"
echo "  1. API is running at http://localhost:8000"
echo "  2. Python environment with streamlit installed"
echo ""
export API_URL=http://localhost:8000
streamlit run app/streamlit_app.py --server.address localhost --server.port 8501
