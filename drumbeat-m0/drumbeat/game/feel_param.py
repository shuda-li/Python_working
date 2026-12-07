"""手感面板的一行可调参数：读值、写值、步进与显示格式。"""
from __future__ import annotations



class FeelParam:
    def __init__(self, label: str, getter, setter, step: float, fmt: str = "{:.2f}"):
        self.label = label
        self.getter = getter
        self.setter = setter
        self.step = step
        self.fmt = fmt

    def value_str(self) -> str:
        v = self.getter()
        if isinstance(v, str):
            return v
        return self.fmt.format(v)
