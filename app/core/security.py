from datetime import datetime, timedelta, timezone
from jose import jwt, JWTError
from passlib.context import CryptContext
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session
from app.core.config import settings
from app.db.session import get_db
from app.db.models import User
pwd = CryptContext(schemes=['bcrypt'], deprecated='auto')
oauth2 = OAuth2PasswordBearer(tokenUrl='/api/v1/auth/login')
def hash_password(value: str) -> str: return pwd.hash(value)
def verify_password(value: str, hashed: str) -> bool: return pwd.verify(value, hashed)
def create_token(user: User):
    exp = datetime.now(timezone.utc) + timedelta(minutes=settings.access_token_expire_minutes)
    return jwt.encode({'sub': str(user.id), 'role': user.role, 'exp': exp}, settings.secret_key, algorithm='HS256')
def get_current_user(token: str = Depends(oauth2), db: Session = Depends(get_db)) -> User:
    error = HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail='Invalid or expired access token', headers={'WWW-Authenticate':'Bearer'})
    try: uid = jwt.decode(token, settings.secret_key, algorithms=['HS256']).get('sub')
    except JWTError: raise error
    user = db.get(User, int(uid)) if uid else None
    if not user or not user.active: raise error
    return user
def require_roles(*roles):
    def check(user: User = Depends(get_current_user)):
        if user.role not in roles: raise HTTPException(403, 'You do not have permission for this action')
        return user
    return check
