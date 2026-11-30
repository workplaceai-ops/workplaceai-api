from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session
from app.db.session import get_db
from app.db.models import User
from app.core.security import verify_password, create_token, get_current_user
from app.core.serializers import user_out
router = APIRouter()
class LoginIn(BaseModel): email: EmailStr; password: str
@router.post('/login')
def login(data: LoginIn, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == data.email.lower()).first()
    if not user or not user.active or not verify_password(data.password, user.password_hash):
        raise HTTPException(401, 'Incorrect email or password')
    return {'access_token':create_token(user),'token_type':'bearer','user':user_out(user)}
@router.get('/me')
def me(user: User = Depends(get_current_user)): return user_out(user)
