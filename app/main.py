from __future__ import annotations

import os, json, time, uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Depends, HTTPException, Header, UploadFile, File as UpFile, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field
from sqlalchemy.orm import Session
from sqlalchemy import select, func, text

from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

from .db import get_db, ENGINE, Base
from .models import User, Thread, Message, File, FileText, FileChunk, AuditLog, Agent, AgentStarter, AgentKnowledge, ThreadAgent
from .security import require_secret, new_salt, pbkdf2_hash, verify_password, mint_token, decode_token
from .extractors import extract_text
from .retrieval import keyword_retrieve

# Optional OpenAI
try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore

APP_VERSION = "2.0.1"
RAG_MODE = "keyword"

def new_id() -> str:
    return uuid.uuid4().hex

def now_ts() -> int:
    return int(time.time())

def cors_list() -> List[str]:
    raw = os.getenv("CORS_ORIGINS", "").strip()
    if not raw:
        return ["*"]
    return [x.strip() for x in raw.split(",") if x.strip()]

def tenant_mode() -> str:
    return os.getenv("TENANT_MODE", "multi")

def default_tenant() -> str:
    return os.getenv("DEFAULT_TENANT", "public")

def admin_api_key() -> str:
    return os.getenv("ADMIN_API_KEY", "").strip()

def admin_emails() -> List[str]:
    raw = os.getenv("ADMIN_EMAILS", "").strip()
    if not raw:
        return []
    return [x.strip().lower() for x in raw.split(",") if x.strip()]

def enable_streaming() -> bool:
    return os.getenv("ENABLE_STREAMING", "0").strip() in ("1", "true", "True")

def get_org(x_org_slug: Optional[str]) -> str:
    if tenant_mode() == "single":
        return default_tenant()
    return (x_org_slug or default_tenant()).strip() or default_tenant()

class RegisterIn(BaseModel):
    tenant: str = Field(default_tenant(), min_length=1)
    email: EmailStr
    name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=6, max_length=256)

class LoginIn(BaseModel):
    tenant: str = Field(default_tenant(), min_length=1)
    email: EmailStr
    password: str

class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: Dict[str, Any]

class ThreadIn(BaseModel):
    title: str = Field(default="Nova conversa", min_length=1, max_length=200)
    agent_id: Optional[str] = None

class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    created_at: int

class ChatIn(BaseModel):
    thread_id: Optional[str] = None
    agent_id: Optional[str] = None
    message: str = Field(min_length=1)
    top_k: int = 6

class ChatOut(BaseModel):
    thread_id: str
    answer: str
    citations: List[Dict[str, Any]] = []



# ---------------- Agents (Studio) ----------------
class AgentIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    description: Optional[str] = None
    instructions: str = ""
    model: str = "gpt-4o-mini"
    temperature: int = 1  # 0..2
    enabled: bool = True
    visibility: str = "org"  # private|org|public

class AgentOut(BaseModel):
    id: str
    org_slug: str
    name: str
    description: Optional[str] = None
    instructions: str
    model: str
    temperature: int
    enabled: bool
    visibility: str
    created_by: Optional[str] = None
    created_at: int
    updated_at: int

class AgentAttachIn(BaseModel):
    file_id: str

class AgentStarterIn(BaseModel):
    text: str = Field(min_length=1, max_length=240)
    sort_order: int = 0

def audit(db: Session, org_slug: str, user_id: Optional[str], action: str, request_id: str, path: str, status_code: int, latency_ms: int, meta: Optional[Dict[str, Any]] = None):
    a = AuditLog(
        id=new_id(),
        org_slug=org_slug,
        user_id=user_id,
        action=action,
        meta=json.dumps(meta or {}, ensure_ascii=False),
        request_id=request_id,
        path=path,
        status_code=status_code,
        latency_ms=latency_ms,
        created_at=now_ts(),
    )
    db.add(a)
    db.commit()

def get_current_user(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = decode_token(token)
        return payload
    except Exception:
        raise HTTPException(status_code=401, detail="Invalid token")

def require_admin(payload: Dict[str, Any]) -> None:
    if payload.get("role") == "admin":
        return
    raise HTTPException(status_code=403, detail="Admin required")

def require_admin_key(x_admin_key: Optional[str]) -> None:
    k = admin_api_key()
    # ADMIN_API_KEY is optional; if not configured, key-auth cannot be used.
    if not k:
        raise HTTPException(status_code=401, detail="ADMIN_API_KEY not configured")
    if not x_admin_key or x_admin_key != k:
        raise HTTPException(status_code=401, detail="Invalid admin key")

def require_admin_access(
    authorization: Optional[str] = Header(default=None),
    x_admin_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    """Allow admin via JWT (role=admin) OR via X-Admin-Key."""
    # 1) JWT path
    if authorization and authorization.lower().startswith("bearer "):
        payload = get_current_user(authorization)
        if payload.get("role") == "admin":
            return payload
        raise HTTPException(status_code=403, detail="Admin required")

    # 2) Admin key path
    require_admin_key(x_admin_key)
    return {"role": "admin", "via": "admin_key"}


def db_ok() -> bool:
    """Return True if database connection is healthy."""
    if ENGINE is None:
        return False
    try:
        from sqlalchemy import text as _text
        with ENGINE.connect() as conn:
            conn.execute(_text("SELECT 1"))
        return True
    except Exception:
        return False


app = FastAPI(title="Orkio API", version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_list(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Railway / Edge hardening: always answer CORS preflight ---
# Some proxies may return 502 if OPTIONS is not answered quickly.
# CORSMiddleware should handle it, but this catch-all guarantees a fast 204.
from fastapi import Response as _Resp

@app.options('/{path:path}')
async def _preflight(path: str):
    return _Resp(status_code=204)


@app.middleware("http")
async def request_id_mw(request: Request, call_next):
    rid = request.headers.get("x-request-id") or new_id()
    start = time.time()
    try:
        resp = await call_next(request)
    finally:
        pass
    resp.headers["x-request-id"] = rid
    resp.headers["x-orkio-version"] = APP_VERSION
    return resp


def init_db(retries: int = 12, delay_s: float = 1.5) -> None:
    """Create DB tables (idempotent). Retries to handle cold-start DB readiness."""
    if ENGINE is None:
        raise RuntimeError("DATABASE_URL not configured")
    last_err = None
    for i in range(max(1, retries)):
        try:
            Base.metadata.create_all(bind=ENGINE)
            return
        except Exception as e:
            last_err = e
            try:
                print(f"[init_db] attempt {i+1}/{retries} failed: {e}")
            except Exception:
                pass
            time.sleep(delay_s)
    raise last_err  # type: ignore

@app.on_event("startup")
def _startup():
    # Hard safety gate: JWT secret must exist.
    require_secret()

    # DB is optional for smoke tests, but if configured we ensure tables exist.
    if ENGINE is not None:
        try:
            init_db()
        except Exception as e:
            try:
                print(f"[startup] init_db failed: {e}")
            except Exception:
                pass

    # ADMIN_API_KEY is optional. If not set, admin access is granted only via admin-role JWT.
    # (ADMIN_EMAILS controls who becomes admin on register/login.)
    return None


@app.get("/")
def root():
    # Railway default healthcheck may hit "/"
    return {"status": "ok", "service": "orkio-api", "version": APP_VERSION}

@app.get("/health")
def health_root():
    return {"status": "ok", "service": "orkio-api", "version": APP_VERSION}

@app.get("/api/health")
def health():
    return {"status": "ok", "db": "ok" if db_ok() else "down", "version": APP_VERSION, "rag": RAG_MODE}

@app.get("/api/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/api/auth/register", response_model=TokenOut)
def register(inp: RegisterIn, db: Session = Depends(get_db)):
    org = (inp.tenant or default_tenant()).strip()
    email = inp.email.lower().strip()
    # auto-admin
    role = "admin" if email in admin_emails() else "user"

    existing = db.execute(select(User).where(User.org_slug == org, User.email == email)).scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=409, detail="Email already registered")

    salt = new_salt()
    pw_hash = pbkdf2_hash(inp.password, salt)
    u = User(id=new_id(), org_slug=org, email=email, name=inp.name.strip(), role=role, salt=salt, pw_hash=pw_hash, created_at=now_ts())
    db.add(u)
    db.commit()

    token = mint_token({"sub": u.id, "org": org, "email": u.email, "name": u.name, "role": u.role})
    return {"access_token": token, "token_type": "bearer", "user": {"id": u.id, "email": u.email, "name": u.name, "role": u.role}}

@app.post("/api/auth/login", response_model=TokenOut)
def login(inp: LoginIn, db: Session = Depends(get_db)):
    org = (inp.tenant or default_tenant()).strip()
    email = inp.email.lower().strip()
    u = db.execute(select(User).where(User.org_slug == org, User.email == email)).scalar_one_or_none()
    if not u or not verify_password(inp.password, u.salt, u.pw_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = mint_token({"sub": u.id, "org": org, "email": u.email, "name": u.name, "role": u.role})
    return {"access_token": token, "token_type": "bearer", "user": {"id": u.id, "email": u.email, "name": u.name, "role": u.role}}

@app.get("/api/threads")
def list_threads(x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    rows = db.execute(select(Thread).where(Thread.org_slug == org).order_by(Thread.created_at.desc())).scalars().all()
    return [{"id": t.id, "title": t.title, "created_at": t.created_at} for t in rows]

@app.post("/api/threads")
def create_thread(inp: ThreadIn, x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    t = Thread(id=new_id(), org_slug=org, title=inp.title, created_at=now_ts())
    db.add(t)
    db.commit()
    if inp.agent_id:
        ta = ThreadAgent(id=new_id(), org_slug=org, thread_id=t.id, agent_id=inp.agent_id, created_at=now_ts())
        db.add(ta)
        db.commit()
    return {"id": t.id, "title": t.title, "created_at": t.created_at}

@app.get("/api/messages")
def list_messages(thread_id: str, x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    rows = db.execute(select(Message).where(Message.org_slug == org, Message.thread_id == thread_id).order_by(Message.created_at.asc())).scalars().all()
    return [{"id": m.id, "role": m.role, "content": m.content, "created_at": m.created_at} for m in rows]

def _openai_answer(message: str, context_chunks: List[Dict[str, Any]]) -> Optional[str]:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    if not key or OpenAI is None:
        return None
    client = OpenAI(api_key=key)
    ctx = ""
    for c in context_chunks[:6]:
        fn = c.get("filename") or c.get("file_id")
        ctx += f"\n\n[Arquivo: {fn}]\n{c.get('content','')}"
    system = "Você é o Orkio. Responda de forma objetiva. Use o contexto de documentos quando disponível."
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Contexto:\n{ctx}\n\nPergunta: {message}"},
    ]
    try:
        r = client.chat.completions.create(model=model, messages=messages)
        return (r.choices[0].message.content or "").strip()
    except Exception:
        return None

@app.post("/api/chat", response_model=ChatOut)
def chat(inp: ChatIn, x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)

    # Ensure thread
    tid = inp.thread_id
    if not tid:
        t = Thread(id=new_id(), org_slug=org, title="Nova conversa", created_at=now_ts())
        db.add(t)
        db.commit()
        tid = t.id

    # Save user message
    m_user = Message(id=new_id(), org_slug=org, thread_id=tid, role="user", content=inp.message, created_at=now_ts())
    db.add(m_user)
    db.commit()

    # Retrieve context (keyword fallback)
# Retrieve context (keyword fallback)
    allowed_file_ids = None
    if inp.agent_id:
        rows = db.execute(select(AgentKnowledge).where(AgentKnowledge.org_slug == org, AgentKnowledge.agent_id == inp.agent_id)).scalars().all()
        allowed_file_ids = [r.file_id for r in rows] if rows else []
    citations = keyword_retrieve(db, org_slug=org, query=inp.message, top_k=inp.top_k, allowed_file_ids=allowed_file_ids)


    # Answer
    answer = _openai_answer(inp.message, citations)
    if not answer:
        if citations:
            snippet = (citations[0].get("content") or "")[:600]
            fn = citations[0].get("filename") or citations[0].get("file_id")
            answer = f"Encontrei esta informação no documento ({fn}):\n\n{snippet}"
        else:
            answer = "Ainda não encontrei informação nos documentos enviados para responder com precisão. Você pode anexar um documento relacionado?"
    # Save assistant message
    m_ass = Message(id=new_id(), org_slug=org, thread_id=tid, role="assistant", content=answer, created_at=now_ts())
    db.add(m_ass)
    db.commit()

    return {"thread_id": tid, "answer": answer, "citations": citations}

@app.post("/api/files/upload")
async def upload(file: UploadFile = UpFile(...), x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    filename = file.filename or "upload"
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Arquivo muito grande (max 10MB)")

    f = File(id=new_id(), org_slug=org, thread_id=None, filename=filename, mime_type=file.content_type, size_bytes=len(raw), content=raw, extraction_failed=False, created_at=now_ts())
    db.add(f)
    db.commit()

    extracted_chars = 0
    text_content = ""
    try:
        text_content, extracted_chars = extract_text(filename, raw)
        ft = FileText(id=new_id(), org_slug=org, file_id=f.id, text=text_content, extracted_chars=extracted_chars, created_at=now_ts())
        db.add(ft)

        # Chunking (deterministic)
        chunk_chars = int(os.getenv("RAG_CHUNK_CHARS", "1200"))
        overlap = int(os.getenv("RAG_CHUNK_OVERLAP", "200"))
        text_len = len(text_content)
        idx = 0
        pos = 0
        while pos < text_len:
            end = min(text_len, pos + chunk_chars)
            chunk = text_content[pos:end].strip()
            if chunk:
                db.add(FileChunk(id=new_id(), org_slug=org, file_id=f.id, idx=idx, content=chunk, created_at=now_ts()))
                idx += 1
            if end >= text_len:
                break
            pos = max(0, end - overlap)

        db.commit()
    except Exception:
        f.extraction_failed = True
        db.add(f)
        db.commit()

    return {"file_id": f.id, "filename": f.filename, "status": "stored", "extracted_chars": extracted_chars}

@app.get("/api/files")
def list_files(x_org_slug: Optional[str] = Header(default=None), user=Depends(get_current_user), db: Session = Depends(get_db)):
    org = get_org(x_org_slug)
    rows = db.execute(select(File).where(File.org_slug == org).order_by(File.created_at.desc())).scalars().all()
    return [{"id": f.id, "filename": f.filename, "size_bytes": f.size_bytes, "extraction_failed": f.extraction_failed, "created_at": f.created_at} for f in rows]

# --- Admin ---
@app.get("/api/admin/overview")
def admin_overview(_admin=Depends(require_admin_access), db: Session = Depends(get_db)):
    return {
        "tenants": db.execute(select(func.count(func.distinct(User.org_slug)))).scalar_one(),
        "users": db.execute(select(func.count(User.id))).scalar_one(),
        "threads": db.execute(select(func.count(Thread.id))).scalar_one(),
        "messages": db.execute(select(func.count(Message.id))).scalar_one(),
        "files": db.execute(select(func.count(File.id))).scalar_one(),
    }

@app.get("/api/admin/users")
def admin_users(_admin=Depends(require_admin_access), db: Session = Depends(get_db)):
    rows = db.execute(select(User).order_by(User.created_at.desc()).limit(200)).scalars().all()
    return [{"id": u.id, "org_slug": u.org_slug, "email": u.email, "name": u.name, "role": u.role, "created_at": u.created_at} for u in rows]

@app.get("/api/admin/files")
def admin_files(_admin=Depends(require_admin_access), db: Session = Depends(get_db)):
    rows = db.execute(select(File).order_by(File.created_at.desc()).limit(200)).scalars().all()
    return [{"id": f.id, "org_slug": f.org_slug, "filename": f.filename, "size_bytes": f.size_bytes, "extraction_failed": f.extraction_failed, "created_at": f.created_at} for f in rows]



@app.post("/api/system/init_db")
def system_init_db(x_admin_key: Optional[str] = Header(default=None)):
    """One-shot DB bootstrap. Requires ADMIN_API_KEY via X-Admin-Key header."""
    key = (os.getenv("ADMIN_API_KEY") or "").strip()
    if not key:
        raise HTTPException(status_code=400, detail="ADMIN_API_KEY not set")
    if not x_admin_key or x_admin_key != key:
        raise HTTPException(status_code=401, detail="Invalid X-Admin-Key")
    init_db()
    return {"ok": True}


# ---------------- Agents API ----------------

def _agent_to_out(a: Agent) -> AgentOut:
    return AgentOut(
        id=a.id,
        org_slug=a.org_slug,
        name=a.name,
        description=a.description,
        instructions=a.instructions,
        model=a.model,
        temperature=int(a.temperature or 1),
        enabled=bool(a.enabled),
        visibility=a.visibility,
        created_by=a.created_by,
        created_at=a.created_at,
        updated_at=a.updated_at,
    )


@app.get("/api/system/init_db")
def system_init_db_get(admin_key: Optional[str] = None):
    """Convenience init via browser. Provide ?admin_key=... (same as ADMIN_API_KEY)."""
    key = (os.getenv("ADMIN_API_KEY") or "").strip()
    if not key:
        raise HTTPException(status_code=500, detail="ADMIN_API_KEY not configured")
    if (admin_key or "").strip() != key:
        raise HTTPException(status_code=403, detail="Forbidden")
    init_db()
    return {"ok": True}


@app.get("/api/agents", response_model=List[AgentOut])
def list_agents(
    db: Session = Depends(get_db),
    payload: Dict[str, Any] = Depends(get_current_user),
    x_org_slug: Optional[str] = Header(default=None),
):
    org = (x_org_slug or payload.get("org_slug") or payload.get("tenant") or "").strip()
    if not org:
        raise HTTPException(status_code=400, detail="Missing org")
    q = select(Agent).where(Agent.org_slug == org, Agent.enabled == True).order_by(Agent.created_at.desc())
    agents = db.execute(q).scalars().all()
    return [_agent_to_out(a) for a in agents]

@app.post("/api/agents", response_model=AgentOut)
def create_agent(
    inp: AgentIn,
    db: Session = Depends(get_db),
    payload: Dict[str, Any] = Depends(require_admin_access),
    x_org_slug: Optional[str] = Header(default=None),
):
    org = (x_org_slug or payload.get("org_slug") or payload.get("tenant") or "public").strip()
    a = Agent(
        id=new_id(),
        org_slug=org,
        name=inp.name,
        description=inp.description,
        instructions=inp.instructions or "",
        model=inp.model or "gpt-4o-mini",
        temperature=int(inp.temperature or 1),
        enabled=bool(inp.enabled),
        visibility=inp.visibility or "org",
        created_by=payload.get("user_id") or payload.get("sub"),
        created_at=now_ts(),
        updated_at=now_ts(),
    )
    db.add(a)
    db.commit()
    audit(db, org, payload.get("user_id"), "agent.create", meta=json.dumps({"agent_id": a.id}))
    return _agent_to_out(a)

@app.patch("/api/agents/{agent_id}", response_model=AgentOut)
def update_agent(
    agent_id: str,
    inp: AgentIn,
    db: Session = Depends(get_db),
    payload: Dict[str, Any] = Depends(require_admin_access),
    x_org_slug: Optional[str] = Header(default=None),
):
    org = (x_org_slug or payload.get("org_slug") or payload.get("tenant") or "public").strip()
    a = db.execute(select(Agent).where(Agent.org_slug == org, Agent.id == agent_id)).scalar_one_or_none()
    if not a:
        raise HTTPException(status_code=404, detail="Agent not found")
    a.name = inp.name
    a.description = inp.description
    a.instructions = inp.instructions or ""
    a.model = inp.model or a.model
    a.temperature = int(inp.temperature or a.temperature or 1)
    a.enabled = bool(inp.enabled)
    a.visibility = inp.visibility or a.visibility
    a.updated_at = now_ts()
    db.add(a)
    db.commit()
    audit(db, org, payload.get("user_id"), "agent.update", meta=json.dumps({"agent_id": a.id}))
    return _agent_to_out(a)

@app.delete("/api/agents/{agent_id}")
def delete_agent(
    agent_id: str,
    db: Session = Depends(get_db),
    payload: Dict[str, Any] = Depends(require_admin_access),
    x_org_slug: Optional[str] = Header(default=None),
):
    org = (x_org_slug or payload.get("org_slug") or payload.get("tenant") or "public").strip()
    a = db.execute(select(Agent).where(Agent.org_slug == org, Agent.id == agent_id)).scalar_one_or_none()
    if not a:
        raise HTTPException(status_code=404, detail="Agent not found")
    db.delete(a)
    db.commit()
    audit(db, org, payload.get("user_id"), "agent.delete", meta=json.dumps({"agent_id": agent_id}))
    return {"ok": True}

@app.get("/api/agents/{agent_id}/knowledge")
def agent_knowledge(
    agent_id: str,
    db: Session = Depends(get_db),
    payload: Dict[str, Any] = Depends(get_current_user),
    x_org_slug: Optional[str] = Header(default=None),
):
    org = (x_org_slug or payload.get("org_slug") or payload.get("tenant") or "").strip()
    rows = db.execute(select(AgentKnowledge).where(AgentKnowledge.org_slug == org, AgentKnowledge.agent_id == agent_id)).scalars().all()
    file_ids = [r.file_id for r in rows]
    files = []
    if file_ids:
        files = db.execute(select(File).where(File.org_slug == org, File.id.in_(file_ids))).scalars().all()
    return {"file_ids": file_ids, "files": [{"id": f.id, "filename": f.filename, "mime_type": f.mime_type, "size_bytes": f.size_bytes} for f in files]}

@app.post("/api/agents/{agent_id}/knowledge")
def attach_agent_knowledge(
    agent_id: str,
    inp: AgentAttachIn,
    db: Session = Depends(get_db),
    payload: Dict[str, Any] = Depends(require_admin_access),
    x_org_slug: Optional[str] = Header(default=None),
):
    org = (x_org_slug or payload.get("org_slug") or payload.get("tenant") or "public").strip()
    # validate file exists
    f = db.execute(select(File).where(File.org_slug == org, File.id == inp.file_id)).scalar_one_or_none()
    if not f:
        raise HTTPException(status_code=404, detail="File not found")
    # upsert-ish
    exists = db.execute(select(AgentKnowledge).where(AgentKnowledge.org_slug==org, AgentKnowledge.agent_id==agent_id, AgentKnowledge.file_id==inp.file_id)).scalar_one_or_none()
    if exists:
        return {"ok": True, "already": True}
    ak = AgentKnowledge(id=new_id(), org_slug=org, agent_id=agent_id, file_id=inp.file_id, created_at=now_ts())
    db.add(ak)
    db.commit()
    audit(db, org, payload.get("user_id"), "agent.attach_file", meta=json.dumps({"agent_id": agent_id, "file_id": inp.file_id}))
    return {"ok": True}

@app.delete("/api/agents/{agent_id}/knowledge/{file_id}")
def detach_agent_knowledge(
    agent_id: str,
    file_id: str,
    db: Session = Depends(get_db),
    payload: Dict[str, Any] = Depends(require_admin_access),
    x_org_slug: Optional[str] = Header(default=None),
):
    org = (x_org_slug or payload.get("org_slug") or payload.get("tenant") or "public").strip()
    ak = db.execute(select(AgentKnowledge).where(AgentKnowledge.org_slug==org, AgentKnowledge.agent_id==agent_id, AgentKnowledge.file_id==file_id)).scalar_one_or_none()
    if not ak:
        raise HTTPException(status_code=404, detail="Not linked")
    db.delete(ak)
    db.commit()
    audit(db, org, payload.get("user_id"), "agent.detach_file", meta=json.dumps({"agent_id": agent_id, "file_id": file_id}))
    return {"ok": True}



@app.get("/api/admin/audit")
def admin_audit(_admin=Depends(require_admin_access), db: Session = Depends(get_db)):
    rows = db.execute(select(AuditLog).order_by(AuditLog.created_at.desc()).limit(200)).scalars().all()
    out = []
    for a in rows:
        try:
            meta = json.loads(a.meta) if a.meta else {}
        except Exception:
            meta = {}
        out.append(
            {
                "id": a.id,
                "org_slug": a.org_slug,
                "user_id": a.user_id,
                "action": a.action,
                "meta": meta,
                "request_id": a.request_id,
                "path": a.path,
                "status_code": a.status_code,
                "latency_ms": a.latency_ms,
                "created_at": a.created_at,
            }
        )
    return out
