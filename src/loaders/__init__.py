"""数据加载器子包：national / weitong / hospital_src。

- ``national_kpi``   : 国考 55 项指标逐年数据
- ``weitong``        : 卫统 4 表数据
- ``hospital_src``   : 院内源数据（HIS / 财务 / 医务 / 病案首页）
"""

from . import hospital_src  # noqa: F401
from . import national_kpi  # noqa: F401
from . import weitong  # noqa: F401

__all__ = ["hospital_src", "national_kpi", "weitong"]
