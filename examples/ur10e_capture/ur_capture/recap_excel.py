"""Rebuild the operator's read-only Excel report from finalized trials, without robot or Excel dependencies."""

import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
from string import ascii_uppercase
import sys
import tempfile
from typing import NamedTuple
from urllib.parse import quote
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED
from zipfile import ZipFile

TEMPLATE = Path(__file__).with_name("recap_template.xlsx")
REPORTS = {"real": "RECAP实验记录.xlsx", "mujoco": "MuJoCo演练记录.xlsx"}
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"


def flag(value):
    if value is None:
        return None
    return "是" if value else "否"


def read_trial(folder, origin):
    """One row in the template's A:Y order. Only reviewed, consistent labels enter the denominators."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    if meta.get("data_origin", "real") != origin:
        return None
    trial = folder.name
    if trial != meta["trial_id"] or not re.fullmatch(r"[a-zA-Z0-9_-]+", trial):
        raise ValueError("回合 ID 与目录不符")
    split = meta["split"]
    digest = meta["model_sha256"]
    if split not in ("train", "val") or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("无效的数据划分或模型摘要")
    # A recovery is strictly diagnostic. Link only to the playable recovered copy.
    relative = f"{folder.parent.name}/{trial}"
    if folder.parent.name == "pending" and (folder / "recovered/status.json").is_file():
        folder = folder / "recovered"
        relative += "/recovered"
    outcome = json.loads((folder / "outcome.json").read_text(encoding="utf-8"))
    if origin == "real" and (outcome.get("simulation_only") or meta.get("train_allowed") is False):
        return None
    path = meta["checkpoint_path"]
    model = "/".join(Path(path).parts[-2:])
    start = None
    if re.match(r"^\d{8}_\d{6}", trial):
        # The recorder embeds workstation local time. start_ns itself is a monotonic clock.
        stamp = datetime.strptime(trial[:15], "%Y%m%d_%H%M%S")  # noqa: DTZ007
        start = (stamp - datetime(1899, 12, 30)).total_seconds() / 86400  # noqa: DTZ001
    elapsed = (outcome["end_ns"] - meta["start_ns"]) / 1e9
    human = outcome["human_steps"]
    takeover = outcome["interventions"] > 0
    error = "中断恢复，仅供诊断" if folder.name == "recovered" else outcome.get("control_error")
    autonomous = outcome.get("autonomous_success")
    assisted = outcome.get("assisted_success")
    reviewed = folder.parent.name == "reviewed"
    if reviewed and (
        outcome.get("valid_for_comparison") is not True
        or not outcome.get("reviewer")
        or type(autonomous) is not bool
        or type(assisted) is not bool
        or takeover != (human > 0)
        or (autonomous and takeover)
        or (assisted and not takeover)
    ):
        error = error or "复核信息不完整或接管与判分冲突"
    status = "异常" if error else "已复核" if reviewed else "待复核"
    valid = status == "已复核"
    approved = valid and takeover and outcome.get("corrections_approved") is True
    candidate = origin == "real" and split == "train" and approved and human >= 50
    failure = (outcome.get("first_failure_code") or "").strip()
    if valid and not autonomous and not failure:
        failure = "未标注"
    return [
        start,
        model,
        meta["case_id"],
        split,
        status,
        flag(autonomous) if valid else None,
        flag(takeover),
        flag(assisted) if valid and takeover else None,
        failure,
        flag(approved) if valid and takeover else None,
        flag(candidate) if valid else None,
        elapsed,
        human,
        outcome["recorded_steps"],
        outcome.get("first_failure_frame"),
        "全局" if (folder / "base.mp4").is_file() else None,
        "腕部" if (folder / "wrist.mp4").is_file() else None,
        relative,
        trial,
        outcome.get("terminal_reason"),
        error or None,
        outcome.get("reviewer"),
        meta.get("training_config"),
        digest,
        path,
    ]


def collect(root, origin):
    records = {}
    for state in ("pending", "reviewed"):
        parent = root / state
        if not parent.exists():
            continue
        for folder in parent.iterdir():
            if folder.is_symlink() or not folder.is_dir():
                continue
            if (
                state == "pending"
                and not (folder / "outcome.json").exists()
                and not (folder / "recovered/status.json").is_file()
            ):
                continue  # Still recording. save() publishes outcome.json last.
            try:
                row = read_trial(folder, origin)
            except (ValueError, KeyError, TypeError, AttributeError, FileNotFoundError) as exc:
                print(f"Excel 跳过无法读取的回合 {folder}，原因 {exc}", file=sys.stderr)
                continue
            if row is not None:
                records[folder.name] = row  # A review moves the same ID. Prefer the archived copy.
    rows = [dict(zip(ascii_uppercase[:25], records[key], strict=True)) for key in sorted(records, reverse=True)]
    # Two runs may share the same checkpoint path, or even the same short name and step.
    aliases = defaultdict(set)
    for row in rows:
        aliases[row["B"]].add(row["X"])
    for row in rows:
        if len(aliases[row["B"]]) > 1:
            row["B"] += f" ({row['X'][:8]})"
    return rows


class Formula(NamedTuple):
    expression: str
    cached: float | int | None


def summaries(records):
    """Generate Excel formulas and matching cached values for viewers without a calculation engine."""
    last = max(2, len(records) + 1)

    def column(key):
        return f"'每次实验记录'!${key}$2:${key}${last}"

    def group(rows, key, ref):
        # Free-text reasons can contain Excel wildcard/operator characters. Match them literally.
        def count(*, total=None, **criteria):
            tests = [f"--({column(key)}={ref})"]
            tests.extend(f'--({column(k)}="{v}")' for k, v in criteria.items())
            if total:
                tests.append(column(total))
            cached = sum((row[total] if total else 1) for row in rows if all(row[k] == v for k, v in criteria.items()))
            return Formula(f"SUMPRODUCT({','.join(tests)})", cached)

        return count

    by_model = defaultdict(list)
    by_failure = defaultdict(list)
    for row in records:
        by_model[row["X"]].append(row)
        if row["E"] == "已复核" and row["I"]:
            by_failure[row["I"].lower()].append(row)

    def rate(num, den, a, b, i):
        return Formula(f'IF({b}{i}=0,"",{a}{i}/{b}{i})', num.cached / den.cached if den.cached else None)

    models = []
    for i, (digest, rows) in enumerate(sorted(by_model.items(), key=lambda item: item[1][0]["B"]), 5):
        count = group(rows, "X", f"$K{i}")
        valid = count(E="已复核")
        auto = count(E="已复核", F="是")
        taken = count(E="已复核", G="是")
        assisted = count(E="已复核", H="是")
        models.append(
            [
                rows[0]["B"],
                valid,
                auto,
                rate(auto, valid, "C", "B", i),
                taken,
                rate(taken, valid, "E", "B", i),
                assisted,
                rate(assisted, taken, "G", "E", i),
                count(E="待复核"),
                count(E="异常"),
                digest,
            ]
        )

    stock = []
    for i, split in enumerate(("train", "val"), 5):
        count = group([row for row in records if row["D"] == split], "D", f"$A{i}")
        valid, auto, assisted = count(E="已复核"), count(F="是"), count(H="是")
        failed = Formula(f"B{i}-C{i}-D{i}", valid.cached - auto.cached - assisted.cached)
        stock.append(
            [
                split,
                valid,
                auto,
                assisted,
                failed,
                count(E="待复核"),
                count(E="异常"),
                count(J="是"),
                count(K="是"),
                count(K="是", total="M"),
            ]
        )
    stock.append(
        ["合计"]
        + [
            Formula(f"SUM({col}5:{col}6)", stock[0][n].cached + stock[1][n].cached)
            for n, col in enumerate("BCDEFGHIJ", 1)
        ]
    )
    failures = []
    for i, rows in enumerate(sorted(by_failure.values(), key=len, reverse=True), 11):
        count = group(rows, "I", f"$A{i}")
        incomplete, assisted = count(E="已复核", F="否"), count(E="已复核", H="是")
        failed = Formula(f"{incomplete.expression}-E{i}", incomplete.cached - assisted.cached)
        failures.append(
            [
                rows[0]["I"],
                count(E="已复核"),
                count(E="已复核", G="否"),
                count(E="已复核", G="是"),
                assisted,
                failed,
                count(E="已复核", K="是"),
            ]
        )
    return models, stock, failures


def set_cell(cell, value):
    """Only Formula objects become executable formulas. Operator text is always literal."""
    cell[:] = []
    cell.attrib.pop("t", None)
    if isinstance(value, Formula):
        ET.SubElement(cell, NS + "f").text = value.expression
        value = value.cached
        if value is None:
            cell.set("t", "str")
            ET.SubElement(cell, NS + "v")
            return
    if value is None or value == "":
        return
    if isinstance(value, str):
        cell.set("t", "inlineStr")
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]", "", value)
        ET.SubElement(ET.SubElement(cell, NS + "is"), NS + "t").text = text[:32767]
    else:
        ET.SubElement(cell, NS + "v").text = str(value)


def fill_rows(sheet, start, rows):
    # The last two rows in each template sheet carry the alternating row styles.
    data = sheet.find(NS + "sheetData")
    styles = data[-2:]
    if int(styles[0].get("r")) != start:
        raise ValueError("Excel 模板行号与记录格式不符")
    del data[-2:]
    for i, values in enumerate(rows, start):
        row = deepcopy(styles[(i - start) % 2])
        row.set("r", str(i))
        for col, cell in zip(ascii_uppercase, row, strict=False):
            cell.set("r", f"{col}{i}")
        for cell, value in zip(row, values, strict=False):
            set_cell(cell, value)
        data.append(row)


def write_workbook(file, records, origin):
    """Fill the bundled layout, using relative links so an entire collection can be moved."""
    models, stock, failures = summaries(records)
    with ZipFile(TEMPLATE) as template:
        parts = {name: template.read(name) for name in template.namelist()}
    names = [f"xl/worksheets/sheet{i}.xml" for i in range(1, 4)]
    detail, comparison, inventory = sheets = [ET.fromstring(parts[name]) for name in names]
    fill_rows(detail, 2, [record.values() for record in records])
    fill_rows(comparison, 5, models)
    fill_rows(inventory, 11, failures)
    for i, values in enumerate(stock, 5):
        row = inventory.find(f"{NS}sheetData/{NS}row[@r='{i}']")
        for cell, value in zip(row, values, strict=True):
            set_cell(cell, value)

    if origin == "mujoco":
        set_cell(comparison.find(f".//{NS}c[@r='A2']"), "MuJoCo 演练结果")
        set_cell(
            comparison.find(f".//{NS}c[@r='A3']"),
            "仅汇总已复核的动作回放演练。接管后成功率按接管回合计算，分母为零时留空。",
        )
        set_cell(inventory.find(f".//{NS}c[@r='A2']"), "MuJoCo 演练库存")
        set_cell(
            inventory.find(f".//{NS}c[@r='A3']"), "演练接管可包含键盘和专家操作。所有演练回合均排除在真机训练之外。"
        )

    last = max(2, len(records) + 1)
    pane = detail.find(f".//{NS}pane")
    pane.attrib.update(xSplit="2", topLeftCell="C2", activePane="bottomRight")
    conditional = detail.find(NS + "conditionalFormatting")
    conditional.set("sqref", f"E2:E{last}")
    detail.insert(list(detail).index(conditional), ET.Element(NS + "autoFilter", ref=f"A1:Y{last}"))
    if records:
        links = ET.Element(NS + "hyperlinks")
        detail.insert(list(detail).index(conditional) + 1, links)
        rels = ET.Element("Relationships", xmlns=PACKAGE)
        for i, record in enumerate(records, 2):
            for col, tail in (("P", "/base.mp4"), ("Q", "/wrist.mp4"), ("R", "/")):
                if not record[col]:
                    continue
                ref = f"{col}{i}"
                ET.SubElement(links, NS + "hyperlink", {f"{{{REL}}}id": ref}, ref=ref)
                ET.SubElement(
                    rels,
                    "Relationship",
                    Id=ref,
                    Type=REL + "/hyperlink",
                    Target=quote(record["R"] + tail),
                    TargetMode="External",
                )
        parts["xl/worksheets/_rels/sheet1.xml.rels"] = ET.tostring(rels, encoding="utf-8")

    for name, sheet in zip(names, sheets, strict=True):
        parts[name] = ET.tostring(sheet, encoding="utf-8", xml_declaration=True)
    with ZipFile(file, "w", compression=ZIP_DEFLATED) as workbook:
        for name, data in parts.items():
            workbook.writestr(name, data)


def rebuild(root, origin="real"):
    root = Path(root).resolve(strict=True)
    if not any((root / state).is_dir() for state in ("pending", "reviewed")):
        raise ValueError("请选择含 pending 或 reviewed 的录制根目录")
    target = root / REPORTS[origin]
    # Serialize offline and in-session reviews before taking a fresh snapshot.
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        records = collect(root, origin)
        with tempfile.NamedTemporaryFile(dir=root, prefix=".recap-", delete=False) as file:
            temporary = Path(file.name)
            try:
                write_workbook(file, records, origin)
                file.flush()
                os.fsync(file.fileno())
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    finally:
        os.close(fd)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从已落盘的 RECAP 回合重建 Excel，保留所有原始记录")
    parser.add_argument("root", type=Path, help="包含 pending 和 reviewed 的录制根目录")
    parser.add_argument("--mujoco", action="store_true", help="只汇总独立的仿真演练")
    options = parser.parse_args()
    print(rebuild(options.root, "mujoco" if options.mujoco else "real"))
