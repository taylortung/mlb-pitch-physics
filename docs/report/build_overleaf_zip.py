"""一鍵打包 Overleaf 可直接上傳編譯之 ZIP（含 main.tex 與全部 10 張圖表）並執行 LaTeX 靜態稽核。"""

import argparse
import io
from pathlib import Path
import re
import zipfile

from PIL import Image

REPORT_DIR = Path(__file__).resolve().parent
ROOT_DIR = REPORT_DIR.parent.parent
SRC_FIG_DIR = ROOT_DIR / "figures"
TEX_PATH = REPORT_DIR / "main.tex"
ZIP_PATH = REPORT_DIR / "overleaf_upload.zip"


def audit_tex(tex_text: str) -> list[str]:
    """對 main.tex 執行全面靜態檢查，預防 Overleaf XeLaTeX 編譯錯誤。"""
    errors: list[str] = []

    # 1. 檢查所有 \begin{env} 與 \end{env} 配對
    begins = re.findall(r"\\begin\{([^}]+)\}", tex_text)
    ends = re.findall(r"\\end\{([^}]+)\}", tex_text)
    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", tex_text):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                errors.append(f"環境配對錯誤：遇到 \\end{{{env}}}，堆疊頂端為 {stack[-1] if stack else '空'}")
            else:
                stack.pop()
    if stack:
        errors.append(f"未關閉環境：{stack}")
    if len(begins) != len(ends):
        errors.append(f"\\begin 數量 ({len(begins)}) != \\end 數量 ({len(ends)})")

    # 2. 檢查大括號平衡（忽略 \% 註解行）
    brace_depth = 0
    for lineno, raw_line in enumerate(tex_text.splitlines(), 1):
        # 去除未轉義的 % 後註解
        line = re.sub(r"(?<!\\)%.*$", "", raw_line)
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                i += 2
                continue
            if ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
                if brace_depth < 0:
                    errors.append(f"第 {lineno} 行出現多餘右大括號 }}")
                    brace_depth = 0
            i += 1
    if brace_depth != 0:
        errors.append(f"全篇大括號未平衡：剩餘深度 {brace_depth}")

    # 3. 檢查 \ref / \label 與 \cite / \bibitem 對應
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex_text))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", tex_text))
    missing_refs = refs - labels
    if missing_refs:
        errors.append(f"找不到對應 \\label 的 \\ref：{sorted(missing_refs)}")

    bibitems = set(re.findall(r"\\bibitem\{([^}]+)\}", tex_text))
    cites: set[str] = set()
    for c_group in re.findall(r"\\cite\{([^}]+)\}", tex_text):
        for item in c_group.split(","):
            cites.add(item.strip())
    missing_cites = cites - bibitems
    if missing_cites:
        errors.append(f"找不到對應 \\bibitem 的 \\cite：{sorted(missing_cites)}")

    # 4. 檢查 lstlisting 內不含非 ASCII 字元（避免 XeLaTeX listings UTF-8 報錯）
    for idx, block in enumerate(re.findall(r"\\begin\{lstlisting\}(.*?)\\end\{lstlisting\}", tex_text, re.S), 1):
        non_ascii = [ch for ch in block if ord(ch) > 127]
        if non_ascii:
            errors.append(f"第 {idx} 個 lstlisting 區塊含非 ASCII 字元：{set(non_ascii)}")

    # 5. 檢查圖片檔案是否全部存在
    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_text)
    if not figs:
        errors.append("未找到任何 \\includegraphics 圖檔引用")
    for f in figs:
        if not (SRC_FIG_DIR / f).exists():
            errors.append(f"缺少引用的圖檔：{SRC_FIG_DIR / f}")

    # 6. 檢查非數學區域是否誤留裸露下底線 _ 或易缺字希臘符號
    # 僅簡易抽檢 lstlisting 與 url/texttt/includegraphics/label/ref 之外的文字
    cleaned = re.sub(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", "", tex_text, flags=re.S)
    cleaned = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", "", cleaned, flags=re.S)
    cleaned = re.sub(r"\$[^$]+\$", "", cleaned)
    cleaned = re.sub(r"\\(?:includegraphics(?:\[[^\]]*\])?|label|ref|cite|bibitem|url|texttt|definecolor|set[A-Za-z]+|usepackage(?:\[[^\]]*\])?)\{[^}]*\}", "", cleaned)
    cleaned = re.sub(r"(?<!\\)%.*$", "", cleaned, flags=re.M)
    bad_chars = re.findall(r"[ηΔφσ×±°]", cleaned)
    if bad_chars:
        errors.append(f"純文字區發現未放入數學模式的特殊符號：{set(bad_chars)}")

    return errors


def _compress_png_bytes(src_path: Path, max_width: int = 1400) -> bytes:
    """在記憶體中將高解析度 PNG 縮放並最佳化，不改動原始圖檔，避免 Overleaf 免費版編譯逾時。"""
    with Image.open(src_path) as img:
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[-1])
            img = bg
        elif img.mode != "RGB":
            img = img.convert("RGB")

        if img.width > max_width:
            new_height = round(img.height * (max_width / img.width))
            img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)

        # 使用 256 色量化大幅縮小圖表 PNG 體積，同時保留銳利文字與線條
        quantized = img.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
        buf = io.BytesIO()
        quantized.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


def build_zip(full_res: bool = False) -> Path:
    tex_text = TEX_PATH.read_text(encoding="utf-8")
    errors = audit_tex(tex_text)
    if errors:
        print("=== LaTeX 靜態稽核發現問題 ===")
        for e in errors:
            print("  [ERROR]", e)
        raise SystemExit(1)

    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_text)))
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(TEX_PATH, arcname="main.tex")
        for f in figs:
            src_fig = SRC_FIG_DIR / f
            if full_res:
                zf.write(src_fig, arcname=f"figures/{f}")
            else:
                zf.writestr(f"figures/{f}", _compress_png_bytes(src_fig))

    mode_label = "300 DPI 原圖版（--full）" if full_res else "Overleaf 免費版輕量圖檔（預設，原圖保留不變）"
    print("=== LaTeX 靜態稽核全數通過（0 錯誤）===")
    print(f"主檔：  {TEX_PATH.relative_to(ROOT_DIR)} ({len(tex_text.splitlines())} 行)")
    print(f"收錄圖檔：{len(figs)} 張 PNG（{mode_label}）")
    for f in figs:
        print(f"  - figures/{f}")
    print(f"已產出 Overleaf 打包檔：{ZIP_PATH.relative_to(ROOT_DIR)} ({ZIP_PATH.stat().st_size / 1024 / 1024:.2f} MB)")
    return ZIP_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="打包 Overleaf 上傳用 ZIP")
    parser.add_argument("--full", action="store_true", help="改打包原始 300 DPI 高解析度圖檔")
    args = parser.parse_args()
    build_zip(full_res=args.full)
