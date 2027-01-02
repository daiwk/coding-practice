# Python 源码的相关实现导航

全站已发布的 Python 源码页共用 `scripts/source_refs.py`，不为某个示例维护依赖表、复制实现或手写行号。

- 源码上方的“相关实现”默认展开，可用键盘或触屏折叠。按真实定义模块分组、按定义去重，模块名进入完整源码页，符号名进入定义行。
- import 中的仓库符号和能可靠确认的使用处也可以点击。目标页保留完整实现、原有着色、行号高亮和下载。
- 同标签页导航会记录来源行；浏览器后退或“返回来源”可以回到 import / 调用处。禁用 JavaScript 或存储时，普通链接和行号锚点仍有效；新标签页保留浏览器原生行为。
- 清单在源码区之外，链接只包裹原字符。复制按钮始终读取源码的 `textContent`，不会混入行号、清单或导航文字，原始下载文件也不变。

## 静态解析边界

输入仅限构建器已有的发布白名单，不能因为发现一个 import 就发布额外文件。解析 AST 获取真实定义及作用域，用 tokenize 定位标识符，将 AST 的 UTF-8 字节列换算为字符位置，再与 Pygments 着色交织；整个过程不导入或执行被解析模块。

支持绝对 / 相对导入、别名、多行导入、明确的再导出和模块属性，以及本文件中可确定的函数 / 类引用。函数参数、赋值、推导式、lambda、异常名和模式匹配绑定都会参与遮蔽判断；函数闭包跳过类命名空间。注释、普通字符串、第三方模块和未知对象的同名属性不会因为名称相似而变成链接。

这是保守的源码导航，不是运行时类型分析：多次或条件绑定、跨作用域改写、直接属性改写、循环再导出无法确认时不猜测；不推断实例类型、继承、动态导入、反射或运行时猴子补丁，也不链接未发布文件。可能漏掉部分实际有效的引用，不能据此断言代码能成功运行。模块导入中的链接可直达文件，只有解析到真实类 / 函数定义的项才进入相关实现清单。

## 回归

```bash
python scripts/test_source_refs.py
python scripts/test_site_build.py
python scripts/test_topic_catalog.py
python scripts/build_site.py  # 要求 _site 不存在
python scripts/check_site.py
# 先用 scripts/preview_site.py 在本机启动 /coding-practice/ 预览
node tests/site_browser.cjs
node tests/source_browser.cjs
```

浏览器测试复用站外 Playwright / Chromium（通过 `PLAYWRIGHT_MODULE` 和 `CHROMIUM_EXECUTABLE` 指定），不操作用户桌面，也不在浏览器运行教学 Python。源码回归覆盖截图对应文件的六个 import 符号和 RMSNorm 调用、模块清单、不同目录、相对导入、负例、桌面 / 两种手机宽度、键盘 / 触屏、后退、完整源码和真实剪贴板。
