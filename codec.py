"""Educational DCT codec. DCA1 is a custom format, not JPEG."""
import argparse
import math
import struct
import time
from pathlib import Path
import numpy as np
from PIL import Image

N = 8
HEADER = struct.Struct("<4sIIBB")
Q = np.array([
 [16,11,10,16,24,40,51,61],[12,12,14,19,26,58,60,55],
 [14,13,16,24,40,57,69,56],[14,17,22,29,51,87,80,62],
 [18,22,37,56,68,109,103,77],[24,35,55,64,81,104,113,92],
 [49,64,78,87,103,121,120,101],[72,92,95,98,112,100,103,99]
], dtype=float)
# Orthonormal DCT-II basis, constructed directly from its definition.
C = np.array([[math.sqrt(1/N if u == 0 else 2/N) *
               math.cos(math.pi*(2*x+1)*u/(2*N))
               for x in range(N)] for u in range(N)])
ZIGZAG = sorted(((i,j) for i in range(N) for j in range(N)),
                key=lambda p: (sum(p), -p[0] if sum(p)%2 == 0 else p[0]))

def dct(block):
    return C @ block @ C.T

def idct(coefficients):
    return C.T @ coefficients @ C

def quant_matrix(quality, scale):
    if not 1 <= quality <= 100:
        raise ValueError("Quality must be 1..100")
    factor = 50/quality if quality < 50 else (100-quality)/50
    return np.maximum(1, np.rint(Q * factor * scale/100))

def adaptive_scale(block):
    # Smooth blocks receive stronger quantization; textured blocks weaker.
    sigma = float(np.std(block))
    return int(np.clip(round(150 - sigma*1.5), 55, 150))

def encode(image, quality=50, adaptive=True):
    if image.dtype != np.uint8 or image.ndim not in (2,3):
        raise ValueError("Expected uint8 grayscale or RGB image")
    a = image[:,:,None] if image.ndim == 2 else image
    h,w,k = a.shape
    if k not in (1,3) or not h or not w:
        raise ValueError("Invalid image dimensions")
    quant_matrix(quality, 100)
    padded = np.pad(a, ((0,(-h)%8),(0,(-w)%8),(0,0)), mode="edge")
    out = bytearray(HEADER.pack(b"DCA1",w,h,k,quality))
    for ch in range(k):
        for y in range(0,padded.shape[0],8):
            for x in range(0,padded.shape[1],8):
                block = padded[y:y+8,x:x+8,ch].astype(float)-128
                s = adaptive_scale(block) if adaptive else 100
                q = np.rint(dct(block)/quant_matrix(quality,s)).astype(int)
                pairs=[]; run=0
                for i,j in ZIGZAG:
                    v=int(q[i,j])
                    if v == 0:
                        run += 1
                    else:
                        pairs.append((run,v)); run=0
                out.extend(bytes((s,len(pairs))))
                for run,v in pairs:
                    out.extend(struct.pack("<Bh",run,v))
    return bytes(out)

def decode(data):
    if len(data)<HEADER.size:
        raise ValueError("Truncated header")
    magic,w,h,k,quality=HEADER.unpack_from(data)
    if magic != b"DCA1" or k not in (1,3) or not w or not h:
        raise ValueError("Invalid header")
    quant_matrix(quality,100)
    ph,pw=(h+7)//8*8,(w+7)//8*8
    blocks=ph//8* (pw//8)*k
    if blocks*2 > len(data)-HEADER.size or ph*pw*k > 100_000_000:
        raise ValueError("Invalid image size")
    a=np.empty((ph,pw,k),dtype=np.uint8)
    pos=HEADER.size
    for ch in range(k):
        for y in range(0,ph,8):
            for x in range(0,pw,8):
                if pos+2>len(data): raise ValueError("Truncated block")
                s,count=data[pos:pos+2]; pos+=2
                if not 55<=s<=150 or count>64 or pos+3*count>len(data):
                    raise ValueError("Invalid block")
                q=np.zeros((8,8)); idx=-1
                for _ in range(count):
                    run,v=struct.unpack_from("<Bh",data,pos); pos+=3
                    idx+=run+1
                    if idx>=64 or v==0: raise ValueError("Invalid coefficient")
                    q[ZIGZAG[idx]]=v
                a[y:y+8,x:x+8,ch]=np.clip(np.rint(idct(q*quant_matrix(quality,s))+128),0,255).astype(np.uint8)
    if pos!=len(data): raise ValueError("Trailing data")
    a=a[:h,:w]
    return a[:,:,0] if k==1 else a

def metrics(original, reconstructed, compressed_bytes):
    mse=float(np.mean((original.astype(float)-reconstructed.astype(float))**2))
    return {"MSE":mse,"PSNR_dB":math.inf if mse==0 else 10*math.log10(255**2/mse),
            "ratio_raw_to_encoded":original.nbytes/compressed_bytes,
            "encoded_bytes":compressed_bytes,
            "bits_per_pixel":8*compressed_bytes/(original.shape[0]*original.shape[1])}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    e=sub.add_parser("encode"); e.add_argument("input"); e.add_argument("output")
    e.add_argument("--quality",type=int,default=50,choices=range(1,101))
    e.add_argument("--fixed",action="store_true")
    d=sub.add_parser("decode"); d.add_argument("input"); d.add_argument("output")
    c=sub.add_parser("compare"); c.add_argument("input"); c.add_argument("--quality",type=int,default=50)
    args=p.parse_args()
    if args.command=="decode":
        Image.fromarray(decode(Path(args.input).read_bytes())).save(args.output)
        return
    with Image.open(args.input) as im:
        a=np.array(im.convert("L" if im.mode=="L" else "RGB"))
    for adaptive in ([False,True] if args.command=="compare" else [not args.fixed]):
        t=time.perf_counter(); data=encode(a,args.quality,adaptive)
        encode_ms=(time.perf_counter()-t)*1000
        t=time.perf_counter(); reconstructed=decode(data)
        result=metrics(a,reconstructed,len(data))
        print("adaptive" if adaptive else "fixed",result,
              {"encode_ms":encode_ms,"decode_ms":(time.perf_counter()-t)*1000})
        if args.command=="encode": Path(args.output).write_bytes(data)

if __name__=="__main__":
    main()
