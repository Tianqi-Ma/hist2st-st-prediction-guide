# 工程约定：用 builder 脚本生成 Notebook / Notebook Builder Pattern

> 本仓库的 workflow notebook 是用一个 Python "builder" 脚本生成的，而不是手写 JSON 或在
> Jupyter 里交互式攒出来的。这份文档记录这个约定和踩过的坑，方便你按同样方式扩展。

## 为什么用 builder

- notebook 的 `.ipynb` 是 JSON，手动编辑容易坏；交互式攒出来的 cell 顺序/依赖难复现。
- 用脚本声明 cell 列表 → 一键生成，可版本控制、可 diff、可程序化清洗（本仓库的脱敏脚本
  `scripts/sanitize_notebook.py` 正是利用这一点）。

## 基本写法

```python
import json
cells = []

def md(s: str):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s})

def code(s: str):
    cells.append({"cell_type": "code", "metadata": {},
                  "execution_count": None, "outputs": [], "source": s})

# 关键约定：外层一律用 r""" ... """（raw + 三双引号），
# cell 内代码的 docstring 一律用 ''' ... '''（三单引号）。
# 否则 raw string 会被内层 docstring 提前关闭，触发很难定位的 SyntaxError。
md(r"""# 标题""")
code(r"""def foo():
    '''docstring 用单引号，不要用双引号'''
    return 1""")

nb = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("out.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
```

## 跑通验证流程

1. `python build_xxx.py` 生成 `*.ipynb`。
2. 提取所有 code cell 到一个临时 `.py`，每个 cell 末尾加 `print(">>> CELL N OK", flush=True)`。
3. `nohup python3 -u run_all_cells.py > log 2>&1 &` 后台跑，`tail -f log` 监控。
4. 发现错误立刻定位（靠 `>>> CELL N OK` 能 grep 到失败在哪个 cell）。
5. 全跑通后用 `jupyter nbconvert --to notebook --execute xxx.ipynb` 写入真实 outputs。

**为什么不直接 `nbconvert --execute`**：它没有流式输出，超时/报错时看不到卡在哪个 cell，调试很痛苦。

## 踩过的坑

1. **`MPLBACKEND=Agg` 与 nbconvert 冲突**：用 nbconvert 时**不要**强制 Agg backend——
   jupyter 内核默认 inline backend 会自动把 matplotlib 图捕获进 cell output；Agg 会让
   `plt.show()` 变 no-op，图丢失。但**调试用纯 `python` 跑 cell 时**应该用 Agg，否则
   `plt.show()` 会卡住。
2. **不要用 `sed` 替换三引号**：三个 `'` 和三个 `"` 在转义上很别扭，容易误伤
   `with_suffix('')` 之类的空字符串。要改用 Python 正则匹配整段 `(md|code)\(r"""(.*?)"""\)`。
   最稳的做法是从一开始就遵循"双引号外层 + 单引号内层"的约定。
3. **删掉 `.bak`**：sed 破坏后留下的 backup 是已损坏版本，"恢复"反而拿到坏文件。
