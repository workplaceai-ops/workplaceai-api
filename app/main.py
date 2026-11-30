from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.v1.router import router
from app.core.config import settings
from app.db.session import Base, engine, SessionLocal
from app.db.models import User
from app.core.security import hash_password
Base.metadata.create_all(bind=engine)
Path(settings.upload_dir).mkdir(parents=True,exist_ok=True)
def seed_admin():
    db=SessionLocal()
    try:
        if not db.query(User).filter(User.email==settings.bootstrap_admin_email.lower()).first():
            db.add(User(name='WorkMind Admin',email=settings.bootstrap_admin_email.lower(),password_hash=hash_password(settings.bootstrap_admin_password),role='admin',team=''))
            db.commit()
    finally: db.close()
seed_admin()
app=FastAPI(title=settings.app_name,version='1.0.0')
app.add_middleware(CORSMiddleware,allow_origins=settings.cors_origins,allow_credentials=True,allow_methods=['*'],allow_headers=['*'])
app.include_router(router,prefix='/api/v1')
@app.get('/')
def root(): return {'application':settings.app_name,'docs':'/docs','api':'/api/v1'}
