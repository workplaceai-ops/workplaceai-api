from fastapi import APIRouter
from app.modules.auth.router import router as auth_router
from app.modules.documents.router import router as documents_router
from app.modules.chat.router import router as chat_router
from app.modules.admin_router import router as admin_router
router=APIRouter()
router.include_router(auth_router,prefix='/auth',tags=['authentication'])
router.include_router(documents_router,prefix='/documents',tags=['documents'])
router.include_router(chat_router,prefix='/chat',tags=['employee chat'])
router.include_router(admin_router,prefix='/admin',tags=['administration'])
@router.get('/health',tags=['health'])
def health(): return {'status':'ok'}
