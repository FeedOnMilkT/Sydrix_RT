# 发布步骤

1. 运行 `python3 -m unittest`，不通过就停下。
2. 看 `changes/` 里的文件决定新版本号：有 `breaking-` 开头的升主版本，否则有 `feat-` 开头的升次版本，否则升修订号。升高一位时，后面的位归零。
3. 把新版本号写进 `app.py` 的 `VERSION` 和 `package.json` 的 `version`。
4. 在 `CHANGELOG.md` 的标题下面插入新的一节，格式与已有的相同：`## 版本号 (日期)`，下面每个改动一行 `- 内容`，按文件名排序，内容就是文件里的那句话。
5. 删掉 `changes/` 里已经写进去的文件，保留 `changes/README.md`。
6. 再运行一次测试。
