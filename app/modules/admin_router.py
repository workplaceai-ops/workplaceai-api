from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session
from app.db.session import get_db
from app.db.models import User
from app.core.security import require_roles, hash_password
from app.core.serializers import user_out
router=APIRouter()
ADMIN=require_roles('admin')
class UserCreate(BaseModel): name:str=Field(min_length=1,max_length=160); email:EmailStr; role:str='employee'; team:str=''; password:str='ChangeMe123!'
class UserUpdate(BaseModel): name:str|None=None; email:EmailStr|None=None; role:str|None=None; team:str|None=None; active:bool|None=None; password:str|None=None
VALID={'admin','team_lead','employee'}
@router.get('/users')
def list_users(db:Session=Depends(get_db), user:User=Depends(ADMIN)):
    return [user_out(u) for u in db.query(User).order_by(User.name).all()]
@router.post('/users')
def create_user(data:UserCreate,db:Session=Depends(get_db),user:User=Depends(ADMIN)):
    if data.role not in VALID: raise HTTPException(400,'Invalid role')
    if db.query(User).filter(User.email==data.email.lower()).first(): raise HTTPException(409,'Email already exists')
    row=User(name=data.name,email=data.email.lower(),role=data.role,team=data.team,password_hash=hash_password(data.password))
    db.add(row);db.commit();db.refresh(row);return user_out(row)
@router.patch('/users/{user_id}')
def update_user(user_id:str,data:UserUpdate,db:Session=Depends(get_db),user:User=Depends(ADMIN)):
    row=db.get(User,int(user_id))
    if not row: raise HTTPException(404,'User not found')
    changes=data.model_dump(exclude_unset=True)
    if changes.get('role') and changes['role'] not in VALID: raise HTTPException(400,'Invalid role')
    if 'password' in changes: row.password_hash=hash_password(changes.pop('password'))
    if 'email' in changes: changes['email']=changes['email'].lower()
    for k,v in changes.items(): setattr(row,k,v)
    db.commit();db.refresh(row);return user_out(row)
@router.delete('/users/{user_id}',status_code=204)
def delete_user(user_id:str,db:Session=Depends(get_db),user:User=Depends(ADMIN)):
    row=db.get(User,int(user_id))
    if not row: raise HTTPException(404,'User not found')
    if row.id==user.id: raise HTTPException(400,'You cannot delete your own account')
    db.delete(row);db.commit()
