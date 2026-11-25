"""仅本机端口提供原图标注；服务器使用SSH端口转发访问。"""
import runtime
import argparse
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import io
import json
from pathlib import Path
from urllib.parse import urlparse,parse_qs
from PIL import Image
from annotations import latest,save_label


def serve(dataset,port):
    root=(runtime.ROOT/'datasets'/dataset).resolve(strict=True)
    if root.parent!=runtime.ROOT/'datasets':raise ValueError('数据集路径错误')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    samples={x['id']:x for x in manifest['samples']}
    class Handler(BaseHTTPRequestHandler):
        def send(self,value,kind='application/json; charset=utf-8',code=200):
            data=value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False).encode()
            self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',len(data));self.end_headers();self.wfile.write(data)
        def do_GET(self):
            path=urlparse(self.path);key=parse_qs(path.query).get('id',[''])[0]
            if path.path=='/':return self.send((runtime.ROOT/'programs/annotator.html').read_bytes(),'text/html; charset=utf-8')
            if path.path=='/manifest':return self.send(manifest)
            if key not in samples:return self.send({'error':'样本不存在'},code=404)
            if path.path=='/label':return self.send(latest(root,key))
            if path.path=='/image':
                with Image.open(samples[key]['image']) as raw:
                    output=io.BytesIO();raw.save(output,format='PNG')
                return self.send(output.getvalue(),'image/png')
            self.send({'error':'不存在'},code=404)
        def do_POST(self):
            if self.path!='/label':return self.send({'error':'不存在'},code=404)
            if self.headers.get('Origin') not in (None,f'http://127.0.0.1:{port}',f'http://localhost:{port}'):
                return self.send({'error':'来源不允许'},code=403)
            length=int(self.headers.get('Content-Length',0))
            if not 0<length<20000:return self.send({'error':'请求大小错误'},code=400)
            try:
                data=json.loads(self.rfile.read(length));target=save_label(root,data['id'],data['label'])
            except (ValueError,KeyError) as error:return self.send({'error':str(error)},code=400)
            self.send({'saved':target.name})
    print(f'标注地址：http://127.0.0.1:{port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--port',type=int,default=8766)
    a=p.parse_args();serve(a.dataset,a.port)
