# CI 工作流（待手动添加）

仓库尚无 CI。工作流文件已写好并本地验证（YAML 合法；`pip install -e ".[dev]"`
与 pyproject 的 dev 依赖一致；本地 ruff 全部通过、pytest 176 passed），
但 Muse 的 GitHub App 没有 workflows 权限，无法通过连接器推送
`.github/workflows/` 下的文件（GitHub 返回 403）。请仓库所有者手动添加：

1. 打开 https://github.com/gittopthe1/langgraph-agent-rebuild
2. 点击 **Add file → Create new file**，文件名输入 `.github/workflows/ci.yml`
   （输入斜杠时 GitHub 会自动创建目录）。
3. 把下方 YAML 全文粘贴进去，提交到 `main`。
4. 提交后到 **Actions** 页确认 CI 运行；通过后在 README 标题下加徽章：

   ```markdown
   [![CI](https://github.com/gittopthe1/langgraph-agent-rebuild/actions/workflows/ci.yml/badge.svg)](https://github.com/gittopthe1/langgraph-agent-rebuild/actions/workflows/ci.yml)
   ```

5. CI 生效后可删除本文件。

## ci.yml 全文

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

permissions:
  contents: read

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        python-version: ["3.10", "3.11", "3.12"]
    steps:
      - uses: actions/checkout@v4

      - name: Set up Python ${{ matrix.python-version }}
        uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
          cache: pip

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -e ".[dev]"

      # ruff 规则以 pyproject.toml 的 [tool.ruff] 为准（E4/E7/E9/F/I，行宽 100）
      - name: Lint (ruff)
        run: ruff check .

      # 测试使用确定性 Mock LLM，无需 API Key 与网络
      - name: Test (pytest)
        run: pytest
```
