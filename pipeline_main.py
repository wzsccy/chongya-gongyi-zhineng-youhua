
# ============================================================
# 整合流程：d3plot提取 → FLD距离计算（破裂/起皱）+ 厚度变薄率 → 灰关联度分析
# 可直接运行，也可被 app.py 通过 run() 调用
# ============================================================
import os, sys, glob, subprocess, traceback
from math import fabs

os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from local_settings import load_settings

_SETTINGS = load_settings()
INITIAL_THICKNESS = _SETTINGS["initial_thickness"]
TARGET_STEPS = _SETTINGS["target_steps"]

try:
    from lsreader import D3plotReader, DataType
    HAS_LSREADER = True
except ImportError:
    HAS_LSREADER = False


# ── 辅助函数 ─────────────────────────────────────────────────

def safe_get(dr, dtype, **kwargs):
    try:
        return dr.get_data(dtype, **kwargs)
    except Exception:
        return None


def detect_model_type(dr):
    if safe_get(dr, DataType.D3P_HAS_SHELL_THICKNESS):
        return "shell"
    if safe_get(dr, DataType.D3P_HAS_TSHELL_STRAIN):
        return "tshell"
    if safe_get(dr, DataType.D3P_SHELL_THICKNESS, ist=0, ask_for_numpy_array=True) is not None:
        return "shell"
    if safe_get(dr, DataType.D3P_TSHELL_STRAIN, ist=0, ipt=0, ask_for_numpy_array=True) is not None:
        return "tshell"
    raise RuntimeError("无法判断模型类型（shell/tshell）")


def split_shell_inplane_principal_strain(p1, p2, p3, thickness):
    principal = np.column_stack((p1, p2, p3)).astype(np.float32)
    thickness = np.asarray(thickness, dtype=np.float32)
    thickness_strain = np.asarray(p3, dtype=np.float32).copy()
    valid = thickness > 0
    thickness_strain[valid] = np.log(thickness[valid] / INITIAL_THICKNESS)
    thickness_idx = np.abs(principal - thickness_strain[:, None]).argmin(axis=1)

    inplane_major = np.empty(len(principal), dtype=np.float32)
    inplane_minor = np.empty(len(principal), dtype=np.float32)
    for idx in range(3):
        rows = thickness_idx == idx
        if not rows.any():
            continue
        inplane = np.delete(principal[rows], idx, axis=1)
        inplane_major[rows] = inplane.max(axis=1)
        inplane_minor[rows] = inplane.min(axis=1)

    return inplane_major, inplane_minor


def get_shell_dataframe(dr, ist):
    elem_id = np.asarray(
        dr.get_data(DataType.D3P_SHELL_IDS, ist=ist, ask_for_numpy_array=True),
        dtype=np.int64,
    )
    p1 = np.asarray(
        dr.get_data(DataType.D3P_SHELL_MAX_PRINCIPAL_STRAIN, ist=ist, ipt=0, ask_for_numpy_array=True),
        dtype=np.float32,
    )
    p2 = np.asarray(
        dr.get_data(DataType.D3P_SHELL_2ND_PRINCIPAL_STRAIN, ist=ist, ipt=0, ask_for_numpy_array=True),
        dtype=np.float32,
    )
    p3 = np.asarray(
        dr.get_data(DataType.D3P_SHELL_MIN_PRINCIPAL_STRAIN, ist=ist, ipt=0, ask_for_numpy_array=True),
        dtype=np.float32,
    )
    thickness = np.asarray(
        dr.get_data(DataType.D3P_SHELL_THICKNESS, ist=ist, ask_for_numpy_array=True),
        dtype=np.float32,
    )
    major, minor = split_shell_inplane_principal_strain(p1, p2, p3, thickness)

    sizes = {len(elem_id), len(major), len(minor), len(thickness)}
    if len(sizes) != 1:
        raise RuntimeError(
            f"Shell arrays are not aligned: ids={len(elem_id)}, major={len(major)}, "
            f"minor={len(minor)}, thickness={len(thickness)}"
        )

    thinning = (INITIAL_THICKNESS - thickness) / INITIAL_THICKNESS
    return pd.DataFrame(
        {
            "ElementID": elem_id,
            "MajorStrain": major,
            "MinorStrain": minor,
            "Thickness": thickness,
            "Thinning": thinning,
        }
    )


def get_tshell_dataframe(dr, ist):
    elem_id = np.asarray(
        dr.get_data(DataType.D3P_TSHELL_IDS, ist=ist, ask_for_numpy_array=True),
        dtype=np.int64,
    )
    major = np.asarray(
        dr.get_data(DataType.D3P_TSHELL_MAX_PRINCIPAL_STRAIN, ist=ist, ipt=0, ask_for_numpy_array=True),
        dtype=np.float32,
    )
    minor = np.asarray(
        dr.get_data(DataType.D3P_TSHELL_2ND_PRINCIPAL_STRAIN, ist=ist, ipt=0, ask_for_numpy_array=True),
        dtype=np.float32,
    )

    sizes = {len(elem_id), len(major), len(minor)}
    if len(sizes) != 1:
        raise RuntimeError(
            f"Tshell arrays are not aligned: ids={len(elem_id)}, major={len(major)}, minor={len(minor)}"
        )

    thickness = INITIAL_THICKNESS * np.exp(-(major + minor))
    thinning = (INITIAL_THICKNESS - thickness) / INITIAL_THICKNESS
    return pd.DataFrame(
        {
            "ElementID": elem_id,
            "MajorStrain": major,
            "MinorStrain": minor,
            "Thickness": thickness,
            "Thinning": thinning,
        }
    )


def find_d3plot(folder_path, case_id):
    """递归查找 {case_id}.d3plot，支持嵌套目录"""
    for root, _, files in os.walk(folder_path):
        if f"{case_id}.d3plot" in files:
            return os.path.join(root, f"{case_id}.d3plot")
    return None


def parse_case_id(folder_path):
    """从 1_output 这类目录名中解析方案号。"""
    name = os.path.basename(os.path.normpath(folder_path))
    prefix = name.split("_", 1)[0]
    try:
        return int(prefix)
    except ValueError as exc:
        raise ValueError(f"方案目录名必须以数字开头: {folder_path}") from exc


def list_output_folders(d3plot_root):
    if not os.path.isdir(d3plot_root):
        raise FileNotFoundError(f"d3plot 数据根目录不存在: {d3plot_root}")

    folders = glob.glob(os.path.join(d3plot_root, "*_output"))
    valid = []
    skipped = []
    for folder in folders:
        try:
            parse_case_id(folder)
        except ValueError:
            skipped.append(folder)
        else:
            valid.append(folder)

    for folder in skipped:
        print(f"  跳过非数字方案目录: {folder}")
    return sorted(valid, key=parse_case_id)


def _extract_one_direct(folder_path, case_id, output_dir, ist=None):
    return extract_one(folder_path, case_id, output_dir, ist=ist, isolated=False)


def _run_extract_child(folder_path, case_id, output_dir, ist=None):
    args = [
        sys.executable,
        "--pipeline-extract-one",
        "--folder", os.path.abspath(folder_path),
        "--case", str(case_id),
        "--outdir", os.path.abspath(output_dir),
    ]
    if ist is not None:
        args.extend(["--ist", str(ist)])

    env = os.environ.copy()
    env["PIPELINE_CHILD"] = "1"
    completed = subprocess.run(
        args,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    if completed.stdout:
        print(completed.stdout, end="" if completed.stdout.endswith("\n") else "\n")
    if completed.returncode != 0:
        step = "最后一步" if ist is None else f"ist={ist}"
        print(f"  [{case_id}] 子进程读取失败（{step}），退出码={completed.returncode}，跳过。")
        return None

    xlsx_out = os.path.join(output_dir, f"{case_id}.xlsx")
    if not os.path.exists(xlsx_out):
        print(f"  [{case_id}] 子进程结束但未生成文件: {xlsx_out}")
        return None
    return xlsx_out


def extract_one(folder_path, case_id, output_dir, ist=None, isolated=True):
    """提取单个方案的单个时间步数据。ist=None 时取最后一步。"""
    if isolated and getattr(sys, "frozen", False) and os.environ.get("PIPELINE_CHILD") != "1":
        return _run_extract_child(folder_path, case_id, output_dir, ist)

    xlsx_out = os.path.join(output_dir, f"{case_id}.xlsx")
    d3plot_path = find_d3plot(folder_path, case_id)
    if not d3plot_path:
        print(f"  [{case_id}] 未找到 .d3plot 文件，跳过。")
        return None
    if os.path.exists(xlsx_out):
        print(f"  [{case_id}] 已存在 XLSX，将删除后重新提取: {xlsx_out}")
        os.remove(xlsx_out)
    print(f"  [{case_id}] 读取: {d3plot_path}")
    dr = None
    try:
        dr = D3plotReader(d3plot_path)
        num_states = dr.get_data(DataType.D3P_NUM_STATES)
        print(f"  [{case_id}] num_states={num_states}")
        if not num_states:
            print(f"  [{case_id}] 无时间步数据，跳过。")
            return None
        if ist is None:
            ist = num_states - 1
        if ist >= num_states:
            print(f"  [{case_id}] 第{ist}步超出范围（共{num_states}步），跳过。")
            return None
        model_type = detect_model_type(dr)
        print(f"  [{case_id}] 模型类型: {model_type}, 使用第{ist}步（共{num_states}步）")
        df = get_shell_dataframe(dr, ist) if model_type == "shell" else get_tshell_dataframe(dr, ist)
        df.to_excel(xlsx_out, index=False, engine="openpyxl")
        print(f"  [{case_id}] 提取完成，{len(df)} 行 → {xlsx_out}")
    except Exception:
        print(f"  [{case_id}] 提取失败: {d3plot_path}")
        traceback.print_exc()
        return None
    finally:
        if dr is not None:
            dr.close()
    return xlsx_out


def extract_one_cli(argv=None):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--case", required=True, type=int)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--ist", type=int, default=None)
    args = parser.parse_args(argv)

    result = _extract_one_direct(args.folder, args.case, args.outdir, args.ist)
    return 0 if result else 2


# ── FLD 曲线 ──────────────────────────────────────────────────

def curve_broken(x):
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    ml, mr = x < 0, x >= 0
    y[ml] = np.polynomial.polynomial.polyval(x[ml], _SETTINGS["broken_curve_left"])
    y[mr] = np.polynomial.polynomial.polyval(x[mr], _SETTINGS["broken_curve_right"])
    return y


def curve_wrinkled(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + x) - 1.0


def build_tree(curve_func, x_min, x_max, n=10000):
    x_vals = np.linspace(x_min, x_max, n)
    if curve_func is curve_wrinkled:
        x_vals = x_vals[np.abs(x_vals + 1) > 1e-8]
    y_vals = curve_func(x_vals)
    valid = np.isfinite(y_vals)
    return KDTree(np.column_stack((x_vals[valid], y_vals[valid])))


def compute_metrics(data_path, tree_b, tree_w, case_id=None):
    df = pd.read_excel(data_path, engine="openpyxl")
    pts = df[["MinorStrain", "MajorStrain"]].values.astype(float)
    x_vals, y_vals = pts[:, 0], pts[:, 1]
    dist_b, _ = tree_b.query(pts)
    broken_y = curve_broken(x_vals)
    above = y_vals > broken_y
    y1 = float(dist_b[above].max()) if above.any() else 0.0
    if not above.any():
        label = f"方案 {case_id}" if case_id is not None else os.path.basename(data_path)
        max_margin = float((y_vals - broken_y).max())
        print(f"  [{label}] 无破裂超限点，y1=0；最大破裂裕量={max_margin:.6f}")
    dist_w, _ = tree_w.query(pts)
    below = y_vals < curve_wrinkled(x_vals)
    y2 = float(dist_w[below].max()) if below.any() else 0.0
    t_min, t_max = INITIAL_THICKNESS * 0.2, INITIAL_THICKNESS * 2.0
    if "Thickness" in df.columns:
        mask = (df["Thickness"] > t_min) & (df["Thickness"] <= t_max)
        df_b = df[mask] if mask.any() else df
        y3 = float(df_b["Thinning"].max()) if "Thinning" in df_b.columns \
             else float(((INITIAL_THICKNESS - df_b["Thickness"]) / INITIAL_THICKNESS).max())
    elif "Thinning" in df.columns:
        y3 = float(df["Thinning"].max())
    else:
        y3 = float("nan")
    return y1, y2, y3


# ── 分析函数（步骤2-4）────────────────────────────────────────
def run_analysis(extracted_csvs, xlsx_abs, output_dir, tree_b, tree_w):
    """对给定的提取结果执行：计算y1/y2/y3 → 灰关联度 → 写入xlsx"""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment
    from openpyxl.utils import get_column_letter

    os.makedirs(output_dir, exist_ok=True)

    # ── 计算 y1/y2/y3 ────────────────────────────────────────
    metrics = {}
    for case_id in sorted(extracted_csvs):
        y1, y2, y3 = compute_metrics(extracted_csvs[case_id], tree_b, tree_w, case_id)
        metrics[case_id] = (y1, y2, y3)
        print(f"  方案 {case_id:2d}: y1={y1:.6f}  y2={y2:.6f}  y3={y3:.6f}")
    print(f"共计算 {len(metrics)} 个方案的指标。")

    if not metrics:
        print("  无有效指标，跳过分析。")
        return

    # ── 灰关联度分析 ─────────────────────────────────────────
    df_xlsx = pd.read_excel(xlsx_abs, header=1)
    df_sim  = df_xlsx.iloc[:, :7].copy()
    df_sim.columns = ["序号", "压边力", "内拉深筋高度", "内外凸筋圆角半径",
                      "内外凹筋圆角半径", "外拉深筋高度", "摩擦系数"]
    df_sim["序号"] = pd.to_numeric(df_sim["序号"], errors="coerce")
    df_sim = df_sim.dropna(subset=["序号"]).copy()
    df_sim["序号"] = df_sim["序号"].astype(int)

    metrics_df = pd.DataFrame(
        [(k, v[0], v[1], v[2]) for k, v in metrics.items()],
        columns=["序号", "y1_orig", "y2_orig", "y3_orig"]
    )
    df_sim   = df_sim.merge(metrics_df, on="序号", how="left")
    df_valid = df_sim.dropna(subset=["y1_orig", "y2_orig", "y3_orig"]).reset_index(drop=True)
    print(f"有效方案数: {len(df_valid)}")
    if df_valid.empty:
        print("  工艺参数表中没有与提取结果匹配的有效方案，跳过分析。")
        return

    y1_ref = df_valid["y1_orig"].max()
    y2_ref = df_valid["y2_orig"].max()
    y3_ref = df_valid["y3_orig"].min()
    print(f"参考序列: y1_ref={y1_ref:.6f}, y2_ref={y2_ref:.6f}, y3_ref={y3_ref:.6f}")

    m = len(df_valid)
    data = np.zeros((m + 1, 4))
    data[0] = [0, y1_ref, y2_ref, y3_ref]
    for i, row in df_valid.iterrows():
        data[i + 1] = [row["序号"], row["y1_orig"], row["y2_orig"], row["y3_orig"]]

    chaxl = np.zeros((m, 4))
    for i in range(m):
        chaxl[i, 0] = data[i + 1, 0]
        for j in range(1, 4):
            chaxl[i, j] = fabs(data[0, j] - data[i + 1, j])

    min_val, max_val = chaxl[:, 1:].min(), chaxl[:, 1:].max()
    print(f"差序列: 最大={max_val:.6f}, 最小={min_val:.6f}")

    rho = 0.5
    glxs = np.zeros((m, 4))
    for i in range(m):
        glxs[i, 0] = chaxl[i, 0]
        for j in range(1, 4):
            glxs[i, j] = (min_val + rho * max_val) / (chaxl[i, j] + rho * max_val)

    # ── 辅助：DataFrame → 格式化 xlsx ───────────────────────
    def _save_xlsx(df, path, title=None):
        wb2 = Workbook()
        ws2 = wb2.active
        center = Alignment(horizontal="center", vertical="center")
        row_offset = 0
        if title:
            ws2.cell(1, 1).value = title
            ws2.cell(1, 1).alignment = center
            ws2.merge_cells(start_row=1, start_column=1,
                            end_row=1, end_column=len(df.columns))
            ws2.row_dimensions[1].height = 25
            row_offset = 1
        for ci, col_name in enumerate(df.columns, 1):
            c = ws2.cell(row_offset + 1, ci)
            c.value = col_name
            c.alignment = center
        ws2.row_dimensions[row_offset + 1].height = 25
        for ri, row_data in enumerate(df.itertuples(index=False), row_offset + 2):
            for ci, val in enumerate(row_data, 1):
                c = ws2.cell(ri, ci)
                c.value = val
                c.alignment = center
            ws2.row_dimensions[ri].height = 25
        for ci in range(1, len(df.columns) + 1):
            ws2.column_dimensions[get_column_letter(ci)].width = 25
        wb2.save(path)

    # ── 关联系数 xlsx ────────────────────────────────────────
    glxs_df = pd.DataFrame(glxs, columns=["序号", "y1关联系数", "y2关联系数", "y3关联系数"])
    glxs_df["序号"] = glxs_df["序号"].astype(int)
    _save_xlsx(glxs_df, os.path.join(output_dir, "关联系数.xlsx"))
    print(f"关联系数已保存 → {output_dir}\\关联系数.xlsx")

    def gyh(a):
        t = a / a.sum(axis=0)
        c = t.sum(axis=1)
        return c / c.sum()

    pdjz = np.asarray(_SETTINGS["ahp_matrix"], dtype=float)
    w = gyh(pdjz)
    print(f"AHP权重: y1={w[0]:.4f}, y2={w[1]:.4f}, y3={w[2]:.4f}")
    lam_max = ((pdjz @ w) / w).mean()
    cr = (lam_max - 3) / (3 - 1) / 0.58
    print(f"一致性比例 CR={cr:.4f} {'(通过)' if cr < 0.1 else '(不通过)'}")

    gld = glxs[:, 1:] @ w
    result_df = df_valid[["序号", "压边力", "内拉深筋高度", "内外凸筋圆角半径",
                           "内外凹筋圆角半径", "外拉深筋高度", "摩擦系数"]].copy()
    result_df["y1_破裂距离"] = df_valid["y1_orig"].values
    result_df["y2_起皱距离"] = df_valid["y2_orig"].values
    result_df["y3_变薄率"]   = df_valid["y3_orig"].values
    result_df["关联度"]      = gld
    result_df = result_df.sort_values("关联度", ascending=False).reset_index(drop=True)

    # ── 关联度 xlsx ──────────────────────────────────────────
    _save_xlsx(result_df, os.path.join(output_dir, "关联度.xlsx"))
    print(f"关联度结果已保存 → {output_dir}\\关联度.xlsx")
    print(result_df[["序号", "关联度"]].head(10).to_string(index=False))

    # ── 平均关联度 xlsx ──────────────────────────────────────
    param_cols = ["压边力", "内拉深筋高度", "内外凸筋圆角半径", "内外凹筋圆角半径", "外拉深筋高度", "摩擦系数"]
    wb_avg = Workbook()
    ws_avg = wb_avg.active
    ws_avg.title = "平均关联度"
    center = Alignment(horizontal="center", vertical="center")
    cur_row = 1
    for col in param_cols:
        group = result_df.groupby(col)["关联度"].mean().reset_index()
        group.columns = [col, "平均关联度"]
        best = group.loc[group["平均关联度"].idxmax()]
        ws_avg.cell(cur_row, 1).value = col
        ws_avg.cell(cur_row, 1).alignment = center
        ws_avg.merge_cells(start_row=cur_row, start_column=1, end_row=cur_row, end_column=4)
        ws_avg.row_dimensions[cur_row].height = 25
        cur_row += 1
        headers = [col, "平均关联度", "最优值", "最优平均关联度"]
        for ci, cname in enumerate(headers, 1):
            c = ws_avg.cell(cur_row, ci); c.value = cname; c.alignment = center
        ws_avg.row_dimensions[cur_row].height = 25
        cur_row += 1
        for ri, row_data in enumerate(group.itertuples(index=False)):
            for ci, val in enumerate(row_data, 1):
                c = ws_avg.cell(cur_row, ci); c.value = val; c.alignment = center
            ws_avg.row_dimensions[cur_row].height = 25
            cur_row += 1
        first_data_row = cur_row - len(group)
        ws_avg.cell(first_data_row, 3).value = best[col]
        ws_avg.cell(first_data_row, 3).alignment = center
        ws_avg.cell(first_data_row, 4).value = round(float(best["平均关联度"]), 4)
        ws_avg.cell(first_data_row, 4).alignment = center
        cur_row += 2
    for ci in range(1, 5):
        ws_avg.column_dimensions[get_column_letter(ci)].width = 25
    avg_path = os.path.join(output_dir, "平均关联度.xlsx")
    wb_avg.save(avg_path)
    print(f"平均关联度已保存 → {output_dir}\\平均关联度.xlsx")

    # ── 写入工艺参数正交试验数据.xlsx ────────────────────────
    from openpyxl import load_workbook
    import shutil
    out_xlsx = os.path.join(output_dir, os.path.basename(xlsx_abs))
    shutil.copy2(xlsx_abs, out_xlsx)
    wb = load_workbook(out_xlsx)
    ws = wb.active
    header_row, data_start_row = 2, 3

    last_data_col = 1
    for c in range(1, ws.max_column + 1):
        if ws.cell(header_row, c).value not in (None, "", "破裂y1", "起皱y2", "厚度最大变薄率y3"):
            last_data_col = c
    y1_col = last_data_col + 1
    y2_col = last_data_col + 2
    y3_col = last_data_col + 3

    for c in range(y3_col + 1, ws.max_column + 1):
        for r in range(1, ws.max_row + 1):
            ws.cell(r, c).value = None
    while ws.max_column > y3_col:
        ws.delete_cols(ws.max_column)

    ws.cell(header_row, y1_col).value = "破裂y1"
    ws.cell(header_row, y2_col).value = "起皱y2"
    ws.cell(header_row, y3_col).value = "厚度最大变薄率y3"

    written = 0
    for row in ws.iter_rows(min_row=data_start_row, max_row=ws.max_row):
        try:
            cid = int(row[0].value)
        except (TypeError, ValueError):
            continue
        match = result_df[result_df["序号"] == cid]
        r = row[0].row
        if match.empty:
            ws.cell(r, y1_col).value = None
            ws.cell(r, y2_col).value = None
            ws.cell(r, y3_col).value = None
        else:
            ws.cell(r, y1_col).value = round(float(match["y1_破裂距离"].values[0]), 6)
            ws.cell(r, y2_col).value = round(float(match["y2_起皱距离"].values[0]), 6)
            ws.cell(r, y3_col).value = round(float(match["y3_变薄率"].values[0]), 6)
        written += 1

    for col_idx in range(1, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = 25
        for row_idx in range(1, ws.max_row + 1):
            ws.cell(row_idx, col_idx).alignment = center
    for row_idx in range(1, ws.max_row + 1):
        ws.row_dimensions[row_idx].height = 25

    wb.save(out_xlsx)
    print(f"已写入 {written} 行 y1/y2/y3 → {out_xlsx}")


# ── 主流程 ────────────────────────────────────────────────────

def run(d3plot_root=r"数据-d3plot",
        xlsx_path=r"工艺参数正交试验数据.xlsx",
        output_dir=None):
    """
    主流程入口。
    d3plot_root : d3plot 数据根目录
    xlsx_path   : 工艺参数正交试验数据.xlsx（读取工艺参数 + 写入结果）
    output_dir  : 结果输出目录（关联度CSV等），默认与 xlsx 同级的 "输出结果" 文件夹
    """
    xlsx_abs  = os.path.abspath(xlsx_path)
    base_dir  = os.path.dirname(xlsx_abs)
    csv_dir   = os.path.join(base_dir, "提取结果")       # d3plot → XLSX 中间文件
    if output_dir is None:
        output_dir = os.path.join(base_dir, "输出结果")  # 关联度等最终输出
    os.makedirs(csv_dir,    exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # ── 第一步：提取 d3plot ──────────────────────────────────
    print("=" * 60)
    print("第一步：提取 d3plot 数据")
    print("=" * 60)
    if not HAS_LSREADER:
        print("[警告] 未找到 lsreader 库，将直接读取已有 CSV。")

    if not os.path.exists(xlsx_abs):
        raise FileNotFoundError(f"工艺参数表不存在: {xlsx_abs}")

    output_folders = list_output_folders(d3plot_root)
    if output_folders:
        print(f"发现 {len(output_folders)} 个方案目录。")
    else:
        print(f"未在 {d3plot_root} 下发现 *_output 方案目录。")

    extracted_csvs = {}
    if HAS_LSREADER:
        for folder in output_folders:
            case_id = parse_case_id(folder)
            csv_path = extract_one(folder, case_id, csv_dir)
            if csv_path:
                extracted_csvs[case_id] = csv_path
    else:
        for f in glob.glob(os.path.join(csv_dir, "*.xlsx")):
            try:
                case_id = int(os.path.splitext(os.path.basename(f))[0])
            except ValueError:
                print(f"  跳过非方案编号文件: {f}")
            else:
                extracted_csvs[case_id] = f
    print(f"\n共获得 {len(extracted_csvs)} 个方案的XLSX文件。")

    import shutil as _shutil
    extract_out = os.path.join(output_dir, "提取结果")
    os.makedirs(extract_out, exist_ok=True)

    # ── 第一步（补充）：多时间步提取 + 每步独立分析 ──────────
    if HAS_LSREADER:
        print("\n" + "-" * 60)
        print("多时间步提取（从后往前每隔一步）+ 每步独立计算关联度")
        print("-" * 60)
        print("离散化破裂曲线...")
        tree_b = build_tree(curve_broken,   -50.0, 100.0, n=100000)
        print("离散化起皱曲线...")
        tree_w = build_tree(curve_wrinkled, -0.9, 10.0)
        for ist in TARGET_STEPS:
            step_label = f"第{ist + 1}步"
            step_dir = os.path.join(csv_dir, step_label)
            os.makedirs(step_dir, exist_ok=True)
            print(f"\n{'=' * 60}")
            print(f"── 提取 {step_label}（ist={ist}）→ {step_dir}")
            print(f"{'=' * 60}")
            step_csvs = {}
            for folder in output_folders:
                case_id = parse_case_id(folder)
                csv_path = extract_one(folder, case_id, step_dir, ist=ist)
                if csv_path:
                    step_csvs[case_id] = csv_path
            # 复制提取结果到输出目录
            step_out = os.path.join(extract_out, step_label)
            os.makedirs(step_out, exist_ok=True)
            for _f in glob.glob(os.path.join(step_dir, "*.xlsx")):
                _dst = os.path.join(step_out, os.path.basename(_f))
                if os.path.abspath(_f) != os.path.abspath(_dst):
                    _shutil.copy2(_f, _dst)
            print(f"  {step_label} 提取结果已复制 → {step_out}")
            # 对该步骤执行完整分析（y1/y2/y3 + 灰关联度）
            if step_csvs:
                print(f"\n── {step_label} 分析 ──")
                run_analysis(step_csvs, xlsx_abs, step_out, tree_b, tree_w)
                print(f"  {step_label} 分析完成 → {step_out}")
            else:
                print(f"  {step_label} 无有效数据，跳过分析。")

    # ── 第二步~第四步：对最后一步执行完整分析 ────────────────
    print("\n" + "=" * 60)
    print("第二步~第四步：对最后一步执行完整分析")
    print("=" * 60)
    print("离散化破裂曲线...")
    tree_b = build_tree(curve_broken,   -50.0, 100.0, n=100000)
    print("离散化起皱曲线...")
    tree_w = build_tree(curve_wrinkled, -0.9, 10.0)

    run_analysis(extracted_csvs, xlsx_abs, output_dir, tree_b, tree_w)

    # ── 整合所有步骤的工艺参数数据到一个表 ───────────────────
    print("\n" + "=" * 60)
    print("整合所有步骤的工艺参数正交试验数据")
    print("=" * 60)
    all_step_dfs = []
    for ist in TARGET_STEPS:
        step_label = f"第{ist + 1}步"
        step_file = os.path.join(extract_out, step_label, "工艺参数正交试验数据.xlsx")
        if os.path.exists(step_file):
            df_step = pd.read_excel(step_file, header=1)
            df_step.insert(0, "步骤", step_label)
            all_step_dfs.append(df_step)
            print(f"  已读取 {step_label}: {len(df_step)} 行")
        else:
            print(f"  {step_label} 文件不存在，跳过。")
    if all_step_dfs:
        df_all = pd.concat(all_step_dfs, ignore_index=True)
        # 列宽固定25 + 居中 + 行高25
        from openpyxl import Workbook as _Wb
        from openpyxl.styles import Alignment as _Align
        from openpyxl.utils import get_column_letter as _gcl
        wb_all = _Wb()
        ws_all = wb_all.active
        ws_all.title = "全部步骤汇总"
        center = _Align(horizontal="center", vertical="center")
        for ci, col_name in enumerate(df_all.columns, 1):
            c = ws_all.cell(1, ci); c.value = col_name; c.alignment = center
        ws_all.row_dimensions[1].height = 25
        for ri, row_data in enumerate(df_all.itertuples(index=False), 2):
            for ci, val in enumerate(row_data, 1):
                c = ws_all.cell(ri, ci); c.value = val; c.alignment = center
            ws_all.row_dimensions[ri].height = 25
        for ci in range(1, len(df_all.columns) + 1):
            ws_all.column_dimensions[_gcl(ci)].width = 25
        all_path = os.path.join(output_dir, "全部步骤工艺参数汇总.xlsx")
        wb_all.save(all_path)
        print(f"\n已整合 {len(all_step_dfs)} 个步骤，共 {len(df_all)} 行 → {all_path}")
    else:
        print("  无可用数据，未生成汇总表。")

    print("\n" + "=" * 60)
    print("全流程完成！")
    print("=" * 60)
    return output_dir


if __name__ == "__main__":
    run()
