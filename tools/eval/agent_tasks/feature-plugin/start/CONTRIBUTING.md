# 如何增加一种格式

1. 在 `exporters/` 下新建 `<name>_format.py`，写一个继承 `Exporter` 的类，用 `@register` 注册。
2. 在 `exporters/__init__.py` 里导入它，按字母顺序排。
3. `extension` 不带点；`render` 的结果以一个换行结尾，空表也一样。
4. 在 `README.md` 的表里加一行，按字母顺序排。
5. 在 `tests/` 下新建 `test_<name>.py`，至少测普通数据、特殊字符和空表。

不要为了一种新格式改 `base.py` 或别的格式。
