"""从本地文件读取材料与评价参数；公开仓库不提供真实参数。"""
import json
import os
from pathlib import Path
import numpy as np


def load_settings():
    path = Path(os.getenv("OPTIMIZATION_CONFIG", "config.local.json"))
    if not path.is_file():
        raise FileNotFoundError("请按照 README 创建本地参数文件，并设置 OPTIMIZATION_CONFIG。")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    thickness = float(cfg["initial_thickness"])
    if not np.isfinite(thickness) or thickness <= 0:
        raise ValueError("初始厚度必须是正数。")
    cfg["initial_thickness"] = thickness
    for key in ("broken_curve_left", "broken_curve_right"):
        values = np.asarray(cfg[key], dtype=float)
        if values.shape != (3,) or not np.all(np.isfinite(values)):
            raise ValueError("破裂曲线两侧分别需要三个有限系数。")
    matrix = np.asarray(cfg["ahp_matrix"], dtype=float)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)) or np.any(matrix <= 0):
        raise ValueError("评价矩阵必须是三阶正数矩阵。")
    if not np.allclose(np.diag(matrix), 1) or not np.allclose(matrix * matrix.T, 1):
        raise ValueError("评价矩阵需要满足对角线为一、对应元素互为倒数。")
    if not isinstance(cfg["target_steps"], list) or any(type(i) is not int or i < 0 for i in cfg["target_steps"]):
        raise ValueError("时间步必须是非负整数列表。")
    return cfg
