"""读取已确认的8位无压缩灰度BMP；其他格式直接报错。"""
from pathlib import Path
import struct
import numpy as np


def decode_gray_bmp(raw):
    if len(raw)<1078:raise ValueError('BMP文件过短')
    signature,size,reserved1,reserved2,offset=struct.unpack_from('<2sIHHI',raw)
    dib,width,height,planes,bits,compression,image_size,_,_,colors,_=struct.unpack_from('<IiiHHIIiiII',raw,14)
    if signature!=b'BM' or size!=len(raw) or reserved1 or reserved2:raise ValueError('BMP文件头错误')
    if dib!=40 or width<=0 or height==0 or planes!=1 or bits!=8 or compression!=0 or colors not in (0,256):
        raise ValueError('只支持标准40字节信息头的8位无压缩灰度BMP')
    if offset<1078:raise ValueError('BMP调色板不完整')
    palette=np.frombuffer(raw,dtype=np.uint8,count=1024,offset=54).reshape(256,4)
    if not np.array_equal(palette[:,:3],np.broadcast_to(np.arange(256,dtype=np.uint8)[:,None],(256,3))):
        raise ValueError('BMP调色板不是原样灰度映射')
    stride=(width+3)&~3;needed=stride*abs(height)
    if image_size not in (0,needed) or offset+needed!=len(raw):raise ValueError('BMP像素长度错误')
    pixels=np.frombuffer(raw,dtype=np.uint8,count=needed,offset=offset).reshape(abs(height),stride)[:,:width]
    if height>0:pixels=pixels[::-1]
    return np.ascontiguousarray(pixels)


def read_gray(path):return decode_gray_bmp(Path(path).read_bytes())
