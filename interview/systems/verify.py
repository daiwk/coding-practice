"""本地静态资源/锚点/DOM契约与 Python↔JS 口径校验；无第三方依赖。"""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
import json
import math
import re
import shutil
import subprocess
import sys

from training.lab import Config, estimate, gpipe
from inference.lab import Model, PagedKV, roofline

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
INTEGRATION = {"interview/index.html", "llm_lab/memory.py", "llm_lab/collectives.py",
               "llm_lab/distributed.py", "llm_lab/train.py", "llm_lab/attention.py",
               "llm_lab/serving.py", "chapters/b05_distributed/README.md",
               "chapters/b07_inference/README.md", "chapters/a05_serving_cost/README.md",
               "docs/experiments.md", "docs/verification.md"}


class Page(HTMLParser):
    """只收集本地HTML契约的解析器：ids集合、links文本列表、attrs标签属性列表。

    stack 保存尚未闭合的非void标签名，供结束标签严格配对；不执行HTML脚本、
    不访问链接，也不完整模拟浏览器容错解析，错误以AssertionError指出。
    """
    def __init__(self):
        """启用实体解码并建立四个空收集容器；尚未读取任何页面。"""
        super().__init__(convert_charrefs=True)
        self.ids, self.links, self.attrs, self.stack = set(), [], [], []

    def handle_starttag(self, tag, attrs):
        """消费解析器给的标签名/属性对列表，登记ID/资源链接并压入需闭合标签；返回None。"""
        attrs = dict(attrs)
        self.attrs.append((tag, attrs))
        if "id" in attrs:
            assert attrs["id"] not in self.ids, f"重复 id: {attrs['id']}"
            self.ids.add(attrs["id"])
        self.links.extend(attrs[key] for key in ("href", "src") if key in attrs)
        if tag not in {"area", "base", "br", "col", "embed", "hr", "img", "input",
                       "link", "meta", "param", "source", "track", "wbr"}:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        """要求结束标签等于栈顶并弹栈；嵌套错误或多余结束标签触发断言。"""
        assert self.stack and self.stack[-1] == tag, f"HTML 标签不配对: {tag}, stack={self.stack}"
        self.stack.pop()


def static_check():
    """遍历本系统目录HTML/Markdown，核对资源、锚点及JS引用的DOM ID。

    无函数参数，ROOT/REPO常量定位本地文件；只读文件不执行网页。缺失资源
    仅允许INTEGRATION列出的待整合路径，返回这些路径的set并打印检查摘要。
    --strict-integration下若仍有待整合项则SystemExit；结构/契约不符触发断言。
    同时扫描training页面是验证共享资源，函数本身不会改training目录。
    """
    pages = {}
    pending = set()
    for path in sorted(ROOT.rglob("*.html")):
        page = Page()
        page.feed(path.read_text(encoding="utf8"))
        assert not page.stack, (path, page.stack)
        assert any(t == "html" and a.get("lang") == "zh-CN" for t, a in page.attrs)
        assert any(t == "meta" and a.get("name") == "viewport" for t, a in page.attrs)
        pages[path] = page
    for path, page in pages.items():
        for link in page.links:
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc:
                assert parsed.scheme == "https", f"非HTTPS外链: {link}"
                continue
            assert not parsed.path.startswith("/"), f"不支持子路径的绝对链接: {link}"
            target = (path.parent / unquote(parsed.path)).resolve() if parsed.path else path
            assert target.is_relative_to(REPO), f"链接逃离仓库: {link}"
            if not target.exists():
                rel = target.relative_to(REPO).as_posix()
                assert rel in INTEGRATION, f"缺失资源: {path}: {link}"
                pending.add(rel)
            if target in pages and parsed.fragment:
                assert unquote(parsed.fragment) in pages[target].ids, f"失效锚点: {path}: {link}"
        for _, attrs in page.attrs:
            for key in ("data-target", "data-checklist"):
                if key in attrs:
                    assert attrs[key] in page.ids, f"缺失反馈目标: {attrs[key]}"
    script = (ROOT / "assets/labs.js").read_text(encoding="utf8")
    used_ids = set(re.findall(r"el\('([^']+)'\)", script))
    available = set().union(*(p.ids for p in pages.values()))
    assert used_ids <= available, f"JS引用不存在的id: {used_ids - available}"
    assert not re.search(r"\b(fetch|XMLHttpRequest|localStorage)\s*\(", script)
    print(f"PASS {len(pages)} HTML pages: balanced tags, resources, anchors, mobile viewport, DOM feedback IDs")
    markdown_links = 0
    for path in sorted(ROOT.rglob("*.md")):
        for link in re.findall(r"\[[^\]]+\]\(([^\s)]+)\)", path.read_text(encoding="utf8")):
            parsed = urlsplit(link)
            if parsed.scheme or parsed.netloc:
                continue
            target = (path.parent / unquote(parsed.path)).resolve()
            assert target.is_relative_to(REPO), f"Markdown链接逃离仓库: {link}"
            if not target.exists():
                rel = target.relative_to(REPO).as_posix()
                assert rel in INTEGRATION, f"Markdown缺失资源: {path}: {link}"
                pending.add(rel)
            markdown_links += 1
    print(f"PASS {markdown_links} local Markdown links (GitHub-generated Markdown heading slugs not checked)")
    if pending:
        print("INTEGRATION pending (not authored here): " + ", ".join(sorted(pending)))
        if "--strict-integration" in sys.argv:
            raise SystemExit("集成资源尚未全部恢复，strict检查不通过")
    return pending


def same(actual, expected):
    """递归比较同结构字典/列表/标量；数值容差abs=1e-10、rel=1e-13。

    actual来自JS JSON，expected来自Python参照；键集合/列表长度也须一致，
    不只比较交集。成功None，差异触发断言；不改变任一输入。
    """
    if isinstance(expected, dict):
        assert set(actual) == set(expected), (set(actual), set(expected))
        for key in expected:
            same(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            same(a, b)
    elif isinstance(expected, (int, float)):
        assert math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-13), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def cross_language():
    """把共享JS纯函数与Python参照逐组对拍，打印结果，无参数且正常返回None。

    Node缺失则打印SKIP；存在时启动node -e，读取其JSON，不启动浏览器。
    覆盖96成本配置、45个GPipe网格、9组Roofline、75组四头attention及两份
    页表状态；expected是嵌套字典/列表，same检查数值和形状，失败抛异常。
    """
    if not shutil.which("node"):
        print("SKIP Python↔JS parity: Node not installed (Python labs remain standalone)")
        return
    # 内嵌JS只枚举配置并console.log JSON：attention每项是长度4的头输出，
    # schedules每项为[stage,tick]字符串网格，不是性能采样或在线页面脚本。
    js = """
    const x=require('./assets/labs.js'), out={training:[],schedules:[],roofline:[],attention:[]};
    for(const dp of [1,4])for(const tp of [1,2])for(const pp of [1,2,4])
      for(const m of [1,8])for(const zero of [0,1,2,3])out.training.push(x.training({dp,tp,pp,m,zero}));
    for(let p=1;p<=5;p++)for(let m=1;m<=9;m++)out.schedules.push(x.schedule(p,m));
    for(const b of [1,8,64])for(const h of [1,8,32])out.roofline.push(x.roofline(b,h));
    for(const size of [1,2,3,4,8])for(const pos of [0,1,2])for(const q of [-1000,-2,0,1,1000])
      out.attention.push(x.smallAttention(size,pos,q));
    out.paging=x.paging(2);out.pagingReleased=x.paging(2,true);
    console.log(JSON.stringify(out));
    """
    actual = json.loads(subprocess.run(["node", "-e", js], cwd=ROOT,
                                      text=True, capture_output=True, check=True).stdout)
    expected = {key: [] for key in ("training", "schedules", "roofline", "attention")}
    for dp in (1, 4):
        for tp in (1, 2):
            for pp in (1, 2, 4):
                for m in (1, 8):
                    for zero in range(4):
                        result = estimate(Config(dp=dp, tp=tp, pp=pp, microbatches=m), zero, 125_000_000)
                        expected["training"].append({
                            "world": result["world_size"], "global_batch": result["global_batch_sequences"],
                            "state": result["persistent_state_bytes_per_rank"],
                            "buffer_budget": result["state_plus_full_gather_buffers_bytes"],
                            "dp_sent": result["dp_sent_bytes_per_rank_per_step"],
                            "tp_sent": result["tp_sent_bytes_per_rank_per_step"],
                            "pp_replica_sent": result["pp_sent_bytes_all_ranks_one_dp_replica_per_step"],
                            "ticks": 2 * (m + pp - 1), "bubble": result["ideal_gpipe_bubble_fraction"]})
    for p in range(1, 6):
        for m in range(1, 10):
            grid = [["."] * (2 * (p + m - 1)) for _ in range(p)]
            for e in gpipe(p, m):
                grid[e.stage][e.start] = e.kind + str(e.microbatch)
            expected["schedules"].append(grid)
    for batch in (1, 8, 64):
        for hkv in (1, 8, 32):
            result = roofline(Model(kv_heads=hkv), batch=batch)
            entry = {"kv": result["kv_bytes_per_token_all_layers"], "resident": result["resident_kv_bytes"]}
            for mode in ("prefill", "decode"):
                r = result[mode]
                entry[mode] = {"flops": r["flops"], "bytes": r["ideal_hbm_bytes"],
                               "compute_ms": r["compute_ms"], "memory_ms": r["memory_ms"],
                               "lower_bound_ms": r["lower_bound_ms"]}
            expected["roofline"].append(entry)
    k = [[[1], [2]], [[3], [4]], [[5], [6]]]
    v = [[[2], [20]], [[4], [40]], [[6], [60]]]
    for size in (1, 2, 3, 4, 8):
        cache = PagedKV(size, 8, 2, 1)
        first = min(size, 3)
        cache.append("A", k[:first], v[:first])
        cache.append("B", k[:1], v[:1])
        if first < 3:
            cache.append("A", k[first:], v[first:])
        for pos in (0, 1, 2):
            for q in (-1000, -2, 0, 1, 1000):
                expected["attention"].append([head[0] for head in cache.attend("A", [[q]] * 4, pos)])
        if size == 2:
            def snapshot():
                """复制当前cache页表和有效/分配/空槽计数，返回可与JS paging比较的字典。"""
                stats = cache.stats()
                return {"tables": {s: t[:] for s, t in cache.tables.items()}, "live": stats["live_tokens"],
                        "slots": stats["allocated_slots"], "slack": stats["slack_slots"]}
            expected["paging"] = snapshot()
            cache.release("B")
            expected["pagingReleased"] = snapshot()
    same(actual, expected)
    print("PASS Python↔JS parity: 96 cost configurations, 45 schedules, 9 rooflines, 75 attentions, 2 page states")


if __name__ == "__main__":
    static_check()
    cross_language()
