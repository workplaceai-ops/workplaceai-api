import os
from dotenv import load_dotenv
load_dotenv()
class Settings:
    app_name = os.getenv('APP_NAME', 'WorkMind AI')
    database_url = os.getenv('DATABASE_URL', 'sqlite:///./workmind.db')
    secret_key = os.getenv('SECRET_KEY', 'development-only-change-me')
    access_token_expire_minutes = int(os.getenv('ACCESS_TOKEN_EXPIRE_MINUTES', '720'))
    cors_origins = [x.strip() for x in os.getenv('CORS_ORIGINS', 'http://localhost:5173').split(',') if x.strip()]
    ollama_base_url = os.getenv('OLLAMA_BASE_URL', 'http://127.0.0.1:11434').rstrip('/')
    ollama_model = os.getenv('OLLAMA_MODEL', 'qwen2.5:1.5b')
    upload_dir = os.getenv('UPLOAD_DIR', './storage/uploads')
    max_upload_mb = int(os.getenv('MAX_UPLOAD_MB', '40'))
    bootstrap_admin_email = os.getenv('BOOTSTRAP_ADMIN_EMAIL', 'admin@workmind.local')
    bootstrap_admin_password = os.getenv('BOOTSTRAP_ADMIN_PASSWORD', 'ChangeMe123!')
settings = Settings()
