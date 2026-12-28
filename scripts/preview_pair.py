"""Serve an isolated two-site preview, rewriting public origins only in responses.

Only a built _site and the explicitly provided collections learning directory
are exposed. Git repositories, home directories and their parents are never
served. This is a loopback preview, not a deployment or a build dependency.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mimetypes
from pathlib import Path
from urllib.parse import unquote, urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', type=Path, required=True)
    parser.add_argument('--collections-learning', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8001)
    args = parser.parse_args()
    site, learning = args.site.resolve(), args.collections_learning.resolve()
    assert (site / 'topic-map.json').is_file() and (learning / 'llm-interview/index.html').is_file()
    roots = {'/coding-practice/': site, '/collections/learning/': learning}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = unquote(urlsplit(self.path).path)
            if path == '/':
                self.send_response(302)
                self.send_header('Location', '/collections/learning/llm-interview/index.html')
                self.end_headers()
                return
            for prefix, root in roots.items():
                if not path.startswith(prefix):
                    continue
                target = (root / path[len(prefix):]).resolve()
                if target.is_dir():
                    target = (target / 'index.html').resolve()
                if not target.is_relative_to(root) or not target.is_file() or any(x.startswith('.') for x in target.relative_to(root).parts):
                    break
                data = target.read_bytes()
                if target.suffix in {'.html', '.js', '.json'}:
                    data = data.replace(b'https://daiwk.github.io/coding-practice/', b'/coding-practice/')
                    data = data.replace(b'https://daiwk.github.io/collections/', b'/collections/')
                self.send_response(200)
                self.send_header('Content-Type', (mimetypes.guess_type(target)[0] or 'application/octet-stream') + ('; charset=utf-8' if target.suffix in {'.html', '.js', '.json', '.css', '.md', '.py'} else ''))
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)

    print(f'Preview: http://127.0.0.1:{args.port}/collections/learning/llm-interview/index.html', flush=True)
    print('Public origin rewriting is response-only; no files or production URLs were changed.', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
