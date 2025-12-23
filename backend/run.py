from app.main import app

# 运行：
#   python run.py
# 或：
#   uvicorn app.main:app --reload --port 8000

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
