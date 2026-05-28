from dotenv import load_dotenv
import uvicorn

from app.api import app, settings

load_dotenv()


if __name__ == "__main__":
    uvicorn.run(app, host=settings.host, port=settings.port)
