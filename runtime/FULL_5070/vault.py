"""Transactional Windows current-user checkpoints, sealed before they touch SQLite."""
from pathlib import Path
import ctypes as c
from ctypes import wintypes as w
import hashlib
import json
import msvcrt
import os
import re
import sqlite3
import stat

class Fault(Exception):
    """Only fixed codes are printed, never exception details or study values."""

def need(ok,code):
    if not ok: raise Fault(code)

def encode(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode("utf-8")

def digest(b):
    return hashlib.sha256(b).hexdigest()

def key(label,i):
    return f"{label}{i:03d}"

def prefix(keys,label,total):
    subset={s for s in keys if s.startswith(label)}
    n=len(subset)
    need(n<=total and subset=={key(label,i) for i in range(n)},"CHECKPOINT_GAP")
    return n

def safe(p):
    p=Path(p)
    need(p.is_absolute() and p.resolve()==p and not str(p).startswith("\\\\"),"LOCAL_PATH")
    if os.path.lexists(p):
        st=p.stat(follow_symlinks=False)
        need(not st.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
             and (p.is_dir() or (p.is_file() and st.st_nlink==1)),"REDIRECTED_PATH")
    return p

def private_dir(p):
    p=safe(p)
    p.mkdir(exist_ok=True)
    need(p.is_dir(),"FOLDER")
    k=c.WinDLL("kernel32",use_last_error=True)
    f=k.SetFileAttributesW
    f.argtypes=(w.LPCWSTR,w.DWORD)
    f.restype=w.BOOL
    mask=stat.FILE_ATTRIBUTE_NOT_CONTENT_INDEXED
    if not p.stat().st_file_attributes & mask:
        need(f(str(p),p.stat().st_file_attributes | mask),"INDEX_FLAG")
    need(p.stat().st_file_attributes & mask,"INDEX_CHECK")
    return p

class Blob(c.Structure):
    _fields_=[("n",w.DWORD),("p",c.c_void_p)]

def protect(raw,read=False):
    need(isinstance(raw,bytes) and 0<len(raw)<32*1024**2,"RECORD_SIZE")
    buf=c.create_string_buffer(raw)
    src=Blob(len(raw),c.addressof(buf))
    out=Blob()
    lib=c.WinDLL("crypt32",use_last_error=True)
    fn=lib.CryptUnprotectData if read else lib.CryptProtectData
    fn.argtypes=(c.POINTER(Blob),c.c_void_p,c.c_void_p,c.c_void_p,c.c_void_p,w.DWORD,c.POINTER(Blob))
    fn.restype=w.BOOL
    k=c.WinDLL("kernel32",use_last_error=True)
    k.LocalFree.argtypes=[c.c_void_p]
    k.LocalFree.restype=c.c_void_p
    try:
        need(fn(c.byref(src),None,None,None,None,1,c.byref(out)),"DPAPI_PROTECTION_OR_ACCOUNT")
        return c.string_at(out.p,out.n)
    finally:
        if out.p:
            c.memset(out.p,0,out.n)
            k.LocalFree(out.p)
        c.memset(c.addressof(buf),0,len(buf))

class Exclusive:
    def __init__(self,path,existing=False):
        self.path=safe(path)
        self.existing=existing
        self.f=None
    def __enter__(self):
        self.f=self.path.open("r+b" if self.existing else "a+b")
        try:
            self.f.seek(0)
            msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            self.f.close()
            raise Fault("ALREADY_RUNNING") from None
        return self
    def __exit__(self,*exc):
        self.f.close()

class Vault:
    """Only slot identifiers are plain text. A block and removal of its call log commit together."""
    def __init__(self,folder,tag):
        self.root=private_dir(folder)
        self.db=safe(self.root/"state.db")
        self.stamp=safe(self.root/"initialized.v1")
        need(re.fullmatch("[0-9a-f]{64}",tag),"BAD_BINDING")
        self.tag=tag
        self.lock=Exclusive(self.root/"writer.lock")
        self.con=None

    def __enter__(self):
        self.lock.__enter__()
        try:
            for ext in ("-journal","-wal","-shm"):
                safe(Path(str(self.db)+ext))
            if self.stamp.exists():
                need(self.db.is_file() and self.db.stat().st_size>0,"DATABASE_MISSING")
            self.con=sqlite3.connect(self.db,timeout=1,isolation_level=None)
            db=self.con
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA temp_store=MEMORY")
            need(db.execute("PRAGMA journal_mode=DELETE").fetchone()[0]=="delete","JOURNAL")
            db.execute("PRAGMA synchronous=EXTRA")
            db.execute("PRAGMA secure_delete=ON")
            need(db.execute("PRAGMA synchronous").fetchone()==(3,),"DURABILITY")
            need(db.execute("PRAGMA integrity_check").fetchall()==[("ok",)],"DATABASE_DAMAGED")
            rows=db.execute("SELECT type,name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
            if not rows and not self.stamp.exists():
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE entries(slot TEXT PRIMARY KEY,sealed BLOB NOT NULL) WITHOUT ROWID")
                db.execute("INSERT INTO entries VALUES(?,?)",("origin",self._seal("origin",{"schema":1})))
                db.execute("COMMIT")
            else:
                need(rows==[("table","entries")],"SCHEMA")
            need(self.read("origin")=={"schema":1},"ORIGIN")
            if not self.stamp.exists():
                with self.stamp.open("xb") as f:
                    f.write(b"1");f.flush();os.fsync(f.fileno())
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def __exit__(self,*args):
        try:
            if self.con is not None:
                self.con.close()
                self.con=None
        finally:
            self.lock.__exit__(*args)

    def _seal(self,slot,obj):
        raw=encode([self.tag,slot,obj])
        return protect(hashlib.sha256(raw).digest()+raw)

    def keys(self):
        return {s for s, in self.con.execute("SELECT slot FROM entries WHERE slot!='origin'")}

    def read(self,slot):
        row=self.con.execute("SELECT sealed FROM entries WHERE slot=?",(slot,)).fetchone()
        need(row is not None,"MISSING_RECORD")
        raw=protect(row[0],True)
        need(len(raw)>32 and hashlib.sha256(raw[32:]).digest()==raw[:32],"RECORD_INTEGRITY")
        tag,label,val=json.loads(raw[32:])
        need(tag==self.tag,"INPUT_OR_RUNTIME_CHANGED")
        need(label==slot,"RECORD_SWAPPED")
        return val

    def save(self,slot,obj,retire=()):
        need(re.fullmatch("[a-z][a-z0-9]{0,39}",slot) and slot!="origin","SLOT")
        retire=tuple(retire)
        need(not retire or (re.fullmatch("block[0-9]{3,}",slot) and
              all(re.fullmatch("call[0-9]{3,}",k) for k in retire)),"ILLEGAL_RETIRE")
        payload=self._seal(slot,obj)
        db=self.con
        db.execute("BEGIN IMMEDIATE")
        try:
            need(db.execute("SELECT 1 FROM entries WHERE slot=?",(slot,)).fetchone() is None,"ALREADY_SAVED")
            db.execute("INSERT INTO entries VALUES(?,?)",(slot,payload))
            need(encode(self.read(slot))==encode(obj),"WRITE_MISMATCH")
            for k in retire:
                need(db.execute("DELETE FROM entries WHERE slot=?",(k,)).rowcount==1,"INCOMPLETE_BATCH")
            db.execute("COMMIT")
        except BaseException:
            if db.in_transaction:db.execute("ROLLBACK")
            raise
        need(encode(self.read(slot))==encode(obj),"COMMIT_MISMATCH")
