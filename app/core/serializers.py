from app.db.models import User, Document
def user_out(u: User):
    return {'id':str(u.id),'name':u.name,'email':u.email,'role':u.role,'team':u.team or '', 'active':u.active}
def doc_out(d: Document):
    size = f'{d.size_bytes/1048576:.2f} MB' if d.size_bytes >= 1048576 else f'{max(1,round(d.size_bytes/1024))} KB'
    return {'id':str(d.id),'filename':d.filename,'category':d.category,'status':d.status,'size':size,'uploaded':d.uploaded_at.date().isoformat(),'extracted':d.extracted or {},'markdown':d.markdown or ''}
