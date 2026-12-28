"""Serve only the generated site, mounted at the real project Pages prefix."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
import argparse

ROOT = Path(__file__).resolve().parents[1] / '_site'


class Handler(SimpleHTTPRequestHandler):
    """把 /coding-practice/ 挂载到构造时指定的 _site，而非仓库根。

    每次请求通过 self.path 交给标准库静态服务；只提供本机预览，不用于生产授权。
    """
    def do_GET(self):
        """根地址重定向，前缀外 404；剥去前缀后发送静态响应，返回 None。"""
        path = urlsplit(self.path).path
        if path == '/':
            self.send_response(302); self.send_header('Location','/coding-practice/'); self.end_headers(); return
        if not path.startswith('/coding-practice/'):
            self.send_error(404); return
        self.path = self.path[len('/coding-practice'):]
        super().do_GET()

    def do_HEAD(self):
        """仅对挂载前缀发送静态响应头，不发送正文；前缀外（含根地址）为 404。"""
        if not self.path.startswith('/coding-practice/'):
            self.send_error(404); return
        self.path = self.path[len('/coding-practice'):]
        super().do_HEAD()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--port',type=int,default=8000)
    args=parser.parse_args()
    assert (ROOT/'index.html').is_file(), 'build _site first'
    print(f'Preview: http://127.0.0.1:{args.port}/coding-practice/ (only _site is served)',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),partial(Handler,directory=str(ROOT))).serve_forever()
