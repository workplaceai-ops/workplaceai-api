from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from app.db.session import get_db
from app.db.models import Document, User
from app.core.security import require_roles
from app.core.config import settings
from app.core.serializers import doc_out
from app.ai.extraction import extract_with_docling
router = APIRouter()
LEADS = require_roles('team_lead','admin')
ALLOWED = {'.pdf','.docx','.doc','.xlsx','.xls','.pptx','.ppt','.html','.htm','.txt','.md','.png','.jpg','.jpeg','.tif','.tiff'}
class ExtractedUpdate(BaseModel): extracted: dict
@router.get('')
def list_documents(db: Session=Depends(get_db), user: User=Depends(LEADS)):
    rows = db.query(Document).order_by(Document.uploaded_at.desc()).all()
    return [doc_out(d) for d in rows]
@router.post('/upload')
async def upload_document(file: UploadFile=File(...), category: str=Form('General'), db: Session=Depends(get_db), user: User=Depends(LEADS)):
    name = Path(file.filename or 'upload').name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED: raise HTTPException(415, f'Unsupported file type: {suffix}')
    data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if not data: raise HTTPException(400, 'The uploaded file is empty')
    if len(data) > settings.max_upload_mb * 1024 * 1024: raise HTTPException(413, f'Maximum upload size is {settings.max_upload_mb} MB')
    folder = Path(settings.upload_dir); folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'{uuid4().hex}{suffix}'; target.write_bytes(data)
    try:
        extracted, markdown = extract_with_docling(str(target))
        status = 'review'
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise HTTPException(422, f'Docling extraction failed: {exc}')
    row = Document(filename=name, stored_path=str(target), category=category, status=status, size_bytes=len(data), extracted=extracted, markdown=markdown, uploaded_by=user.id)
    db.add(row); db.commit(); db.refresh(row)
    return doc_out(row)
@router.patch('/{document_id}')
def update_document(document_id: str, payload: ExtractedUpdate, db: Session=Depends(get_db), user: User=Depends(LEADS)):
    row = db.get(Document, int(document_id))
    if not row: raise HTTPException(404, 'Document not found')
    if row.status == 'released': raise HTTPException(409, 'Released documents cannot be edited. Delete and upload a new version.')
    row.extracted = payload.extracted
    # Keep preview aligned with the JSON reviewed by the team lead when a markdown value is supplied.
    if isinstance(payload.extracted.get('markdown'), str): row.markdown = payload.extracted['markdown']
    db.commit(); db.refresh(row)
    return doc_out(row)
@router.post('/{document_id}/release')
def release_document(document_id: str, db: Session=Depends(get_db), user: User=Depends(LEADS)):
    row = db.get(Document, int(document_id))
    if not row: raise HTTPException(404, 'Document not found')
    if not row.extracted: raise HTTPException(400, 'Cannot release a document without extracted JSON')
    row.status='released'; row.released_by=user.id; row.released_at=datetime.now(timezone.utc)
    db.commit(); db.refresh(row)
    return doc_out(row)
@router.delete('/{document_id}', status_code=204)
def delete_document(document_id: str, db: Session=Depends(get_db), user: User=Depends(LEADS)):
    row=db.get(Document,int(document_id))
    if not row: raise HTTPException(404,'Document not found')
    Path(row.stored_path).unlink(missing_ok=True)
    db.delete(row); db.commit()
