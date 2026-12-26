"""Single-writer append-only ledger. Only an intact prepared suffix can finish a torn append."""
from pathlib import Path
from contextlib import contextmanager
import os, fcntl, time, datetime, json, zlib, tempfile
from schedules import ROOT,encode,sha

def require(ok,message):
    if not ok: raise RuntimeError(message)

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def syncdir(d):
    fd=os.open(d,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)

def atomic(p,b):
    fd,s=tempfile.mkstemp(dir=p.parent,prefix='.stage-')
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(b); f.flush(); os.fsync(f.fileno())
        os.replace(s,p)
        syncdir(p.parent)
    finally:
        Path(s).unlink(missing_ok=True)

def seal(value):
    return encode({'data':value,'digest':sha(encode(value))})+b'\n'

def unseal(p):
    b=p.read_bytes(); obj=json.loads(b)
    require(b==seal(obj['data']), 'checkpoint digest mismatch')
    return obj['data']

def anchor():
    return sha((ROOT/'FREEZE.json').read_bytes())

def start_cursor():
    return dict(i=0,offset=0,head=anchor())

def append(f,b):
    n=f.write(b)
    require(n==len(b),'short ledger write')
    f.flush()
    os.fsync(f.fileno())

def finish_intent(path):
    p=path/'INTENT'
    if not p.exists(): return False
    ix=unseal(p); old=ix['before']; new=ix['after']
    cur=unseal(path/'CURRENT')
    require(cur==old or cur==new,'stale intent')
    payload=ix['lines'].encode()
    count=old['i']; h=old['head']
    for line in payload.splitlines(keepends=True):
        rec=json.loads(line); count+=1; v=rec['body']
        h=sha(bytes.fromhex(h)+encode(v))
        require(v['i']==count and rec['head']==h and line==encode(rec)+b'\n','invalid pending transaction')
    require(payload and new==dict(head=h,i=count,offset=old['offset']+len(payload)), 'intent bounds')
    f=path/'events.jsonl'
    require(old['offset']<=f.stat().st_size<=new['offset'],'journal size mismatch')
    with f.open('rb') as src:
        src.seek(old['offset']); tail=src.read()
    require(payload.startswith(tail),'divergent last append')
    require(cur==old or tail==payload,'committed data truncated')
    if cur==old:
        with f.open('ab') as out: append(out,payload[len(tail):])
        atomic(path/'CURRENT',seal(new))
    p.unlink();syncdir(path)
    return True

def read_raw(path,ref):
    h=ref['sha256']
    require(len(h)==64 and bytes.fromhex(h).hex()==h,'vector name')
    expect=(2 if ref['dtype']=='bfloat16' else 4)
    require(ref['dtype'] in ('bfloat16','float32'),'bad storage type')
    for dim in ref['shape']:
        require(type(dim)==int and 0<dim<=262144,'invalid dimension')
        expect*=dim
    require(0<expect<=1048576,'vector cap')
    p=path/'vectors'/(h+'.z')
    require(not p.is_symlink() and p.stat().st_size<=1100000,'vector envelope')
    z=zlib.decompressobj();raw=z.decompress(p.read_bytes(),expect+1)
    require(z.eof and not z.unused_data and len(raw)==expect and sha(raw)==h,'bad stored vector')
    return raw

@contextmanager
def exclusive(target,resume):
    base=target.resolve()
    require(base!=ROOT and ROOT not in base.parents and not target.is_symlink(),'external results directory required')
    if not resume:
        base.mkdir(mode=0o700,exist_ok=False)
        syncdir(base.parent)
    fd=os.open(base,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name in ('CURRENT','INTENT','HEAD','events.jsonl','vectors'):
            require(not (base/name).is_symlink(),'ledger symlink')
        if not resume:
            (base/'vectors').mkdir(mode=0o700)
            with (base/'events.jsonl').open('xb') as out: os.fsync(out.fileno())
            atomic(base/'CURRENT',seal(start_cursor()))
        require((base/'vectors').is_dir() and (base/'events.jsonl').is_file(),'incomplete result directory')
        yield base
    finally:
        os.close(fd)

class Deadline(RuntimeError):pass

class Journal:
    def __init__(self,path,until,stop=None):
        self.path=path; self.until=until; self.stop=stop or (lambda:None)
        self.timer=time.monotonic()+max(0,until-time.time())
        self.cursor=unseal(path/'CURRENT')
        require(not (path/'INTENT').exists() and not (path/'HEAD').exists(),'unresolved or closed ledger')
        require((path/'events.jsonl').stat().st_size==self.cursor['offset'],'ledger offset')
        self.busy=False
    @property
    def head(self):return self.cursor['head']
    def check(self):
        reason=self.stop()
        if reason: raise Deadline(str(reason))
        if time.time()>=self.until or time.monotonic()>=self.timer: raise Deadline('work_deadline')
    def event(self,kind,**kw):self.emit([(kind,kw)])
    def emit(self,events):
        require(not self.busy and not getattr(self,'ended',False) and events,'invalid transaction')
        self.busy=True
        prev=self.cursor; counter=prev['i']; h=prev['head']; buf=[]
        for kind,kw in events:
            counter+=1
            v=dict(i=counter,when=utc(),kind=kind,**kw)
            h=sha(bytes.fromhex(h)+encode(v))
            buf.append(encode(dict(body=v,head=h))+b'\n')
        payload=b''.join(buf); nxt=dict(i=counter,offset=prev['offset']+len(payload),head=h)
        p=self.path/'INTENT'; f=self.path/'events.jsonl'
        require(not p.exists() and f.stat().st_size==prev['offset'],'unexpected concurrent modification')
        atomic(p,seal(dict(before=prev,after=nxt,lines=payload.decode())))
        with f.open('ab') as out:append(out,payload)
        atomic(self.path/'CURRENT',seal(nxt))
        p.unlink()
        self.cursor=nxt; self.ended=events[-1][0]=='complete'; self.busy=False
    def vector(self,x):
        import torch
        a=x.detach().cpu().contiguous()
        require(a.dtype in (torch.bfloat16,torch.float32),'vector dtype')
        raw=a.view(torch.uint8).numpy().tobytes(); h=sha(raw)
        dst=self.path/'vectors'/(h+'.z')
        ref=dict(sha256=h,dtype=str(a.dtype).split('.')[-1],shape=list(a.shape))
        if dst.exists():require(read_raw(self.path,ref)==raw,'collision or damaged vector')
        else:atomic(dst,zlib.compress(raw,1))
        return ref
    def restore(self,ref,device):
        import torch
        return torch.frombuffer(bytearray(read_raw(self.path,ref)),dtype=getattr(torch,ref['dtype'])).reshape(ref['shape']).to(device)

