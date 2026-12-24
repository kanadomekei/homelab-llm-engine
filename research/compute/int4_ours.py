"""The same test as int4_tensor_cores.mojo for the product of this engine (expert_cache.linear). Run: ./run.sh research/compute/int4_ours.py"""
import sys; sys.path[:0] = ["/repo"]
import numpy as np
from pathlib import Path
from max import driver
from max.driver import Accelerator, CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops
from engine import gguf
from engine.layers import linear_4
G=DeviceRef.GPU(); dev=Accelerator(); s=InferenceSession(devices=[dev]); K,N=2816,8192
rng=np.random.default_rng(0); sc=rng.uniform(.005,.02,(N,K//32)).astype(np.float16); q=rng.integers(0,256,(N,K//32,16),dtype=np.uint8)
raw=np.concatenate([sc[...,None].view(np.uint8).reshape(N,K//32,2),q],-1)
W=((np.concatenate([q&15,q>>4],-1).astype(np.float32)-8)*sc.astype(np.float32)[...,None]).reshape(N,K)
p=gguf.pack(raw.reshape(N,-1))
p=np.ascontiguousarray(p).reshape(N,-1)
for T in (512,1):
    with Graph(f"o{T}",input_types=[TensorType(DType.bfloat16,(T,K),G),TensorType(DType.uint8,p.shape,G)],custom_extensions=[Path("/repo/engine/gpu")]) as g:
        a,w=[i.tensor for i in g.inputs]; o=linear_4(a,w); g.output(o)
    m=s.load(g); x=rng.standard_normal((T,K),dtype=np.float32); x=(x.view(np.uint32)&0xFFFF0000).view(np.float32)
    A=Buffer.from_numpy((x.view(np.uint32)>>16).astype(np.uint16)).view(DType.bfloat16,(T,K)).to(dev); B=Buffer.from_numpy(p).to(dev); Q=dev.default_queue; t=[]
    for i in range(43):
        e=[driver.DeviceEvent(dev,enable_timing=True) for _ in "ab"]; Q.record_event(e[0]); r=m.execute(A,B); Q.record_event(e[1]); e[1].synchronize(); t.append(e[0].elapsed_time(e[1]))
    y=(r[0].to(CPU()).view(DType.uint16,(T,N)).to_numpy().astype(np.uint32)<<16).view(np.float32)[:,:64]; ref=x@W[:64].T
    print("rows",T,"ms",round(float(np.median(t[3:])),3),"min",round(min(t),3),"relative error",np.linalg.norm(y-ref)/np.linalg.norm(ref),flush=True)
