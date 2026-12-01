import os
import re
import sys
import json
import time
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pydantic import BaseModel
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

# ==========================================
# CẤU HÌNH HIỆU NĂNG & THUẬT NGỮ
# ==========================================
BATCH_SIZE = 50      # Tối ưu số đoạn/lần gọi để tiết kiệm request trong ngày
MAX_WORKERS = 3      # Chạy 3 luồng song song để hạn chế lỗi 429
PROGRESS_FILE = ".translation_progress.json"

KEEP_ENGLISH_TERMS = [
    "gauge", "bulk", "boundary", "horizon", "holographic", "holography",
    "ansatz", "manifold", "metric", "tensor", "spinor", "boson", "fermion",
    "conformal", "scaling dimension", "operator", "correlation function",
    "propagator", "partition function", "action", "Lagrangian", "Hamiltonian",
    "entanglement entropy", "extremal surface", "minimal surface", "modular Hamiltonian",
    "shockwave", "scrambling", "qubit", "tensor network", "MERA", "SYK",
    "renormalization", "RG flow", "UV", "IR", "anomaly", "symmetry breaking",
    "Goldstone", "Higgs", "moduli", "brane", "D-brane", "string", "worldsheet",
    "supergravity", "Killing vector", "geodesic", "Penrose diagram", "Cauchy slice",
    "saddle point", "on-shell", "off-shell", "ward identity", "trace anomaly",
    "central charge", "OPE", "bootstrap", "correlator", "AdS", "CFT", "QFT"
]

SYSTEM_INSTRUCTION = f"""
Bạn là một nhà vật lý lý thuyết chuyên về AdS/CFT, Quantum Gravity và QFT.
Nhiệm vụ: Dịch các đoạn văn bản HTML sau từ tiếng Anh sang tiếng Việt học thuật, tự nhiên, mạch lạc.

QUY TẮC BẮT BUỘC:
1. GIỮ NGUYÊN TIẾNG ANH toàn bộ các thuật ngữ chuyên ngành phổ biến trong giới nghiên cứu, đặc biệt là:
   {", ".join(KEEP_ENGLISH_TERMS)}
   (Ví dụ: viết "lý thuyết gauge trong bulk", "toán tử boundary", "entanglement entropy").
2. GIỮ NGUYÊN TÊN RIÊNG của các nhà vật lý, định lý, mô hình (Maldacena, Witten, Ryu-Takayanagi, Bekenstein-Hawking, Susskind, v.v.).
3. GIỮ NGUYÊN 100% các thẻ HTML inline và các placeholder dạng [[INLINE_0]], [[MATH_0]]. Tuyệt đối không xóa, không đổi tên, không thêm khoảng trắng vào trong placeholder.
"""

class TranslatedItem(BaseModel):
    id: str
    html: str

class BatchResponse(BaseModel):
    items: list[TranslatedItem]

client = genai.Client()
DEAD_MODELS = set()
MODEL_LOCK = threading.Lock()
TOKEN_LOCK = threading.Lock()
TOTAL_TOKENS_USED = 0

VI_STRICT_CHARS_RE = re.compile(
    r'[ăâđêôơưáàạảãấầậẩẫắằặẳẵẹẻẽếềệểễíìịỉĩóòọỏõốồộổỗớờợởỡúùụủũứừựửữýỳỵỷỹ]',
    re.IGNORECASE
)
VI_STOPWORDS = {
    "của", "và", "là", "trong", "với", "được", "một", "các", "những",
    "này", "đó", "khi", "nếu", "thì", "từ", "đến", "trên", "dưới",
    "theo", "như", "về", "tại", "bởi", "vì", "nên", "hoặc", "nhưng",
    "tuy", "để", "giữa", "sau", "trước", "ngoài", "vào", "lên", "xuống",
    "lại", "cũng", "đã", "đang", "sẽ", "không", "chưa", "phải", "có",
    "xét", "gọi", "đặt", "suy"
}

def load_progress():
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_progress(progress_data):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress_data, f, ensure_ascii=False, indent=2)

def compute_file_hash(content_str):
    return hashlib.sha256(content_str.encode("utf-8")).hexdigest()

def is_block_already_vietnamese(masked_html):
    clean = re.sub(r'\[\[(?:INLINE|MATH)_\d+\]\]', ' ', masked_html)
    clean = re.sub(r'<[^>]+>', ' ', clean)
    clean = re.sub(r'\s+', ' ', clean).strip()
    if not clean:
        return True
    if VI_STRICT_CHARS_RE.search(clean):
        return True
    words = set(re.findall(r'\b[a-zA-ZÀ-ỹ]+\b', clean.lower()))
    return bool(words & VI_STOPWORDS)

def get_available_flash_models():
    models = []
    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            actions = getattr(m, "supported_actions", None)
            if actions and "generateContent" not in actions:
                continue
            if "flash" in name and not any(x in name for x in ["2.0", "2.5", "3.0", "3.1", "preview", "image", "audio", "tts", "live", "custom", "thinking"]):
                models.append(name)
    except Exception:
        pass

    def sort_key(name):
        ver_match = re.search(r'(\d+\.\d+)', name)
        ver = float(ver_match.group(1)) if ver_match else 0.0
        return (0 if "lite" in name else 1, -ver)

    models.sort(key=sort_key)
    if not models:
        models = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.7-flash"]
    return models

FLASH_MODELS = get_available_flash_models()
print(f"[*] Danh sách model hoạt động: {FLASH_MODELS}")

TARGET_BLOCK_TAGS = {"p", "li", "td", "th", "blockquote", "figcaption", "dd", "dt", "div"}
ALL_BLOCK_TAGS = TARGET_BLOCK_TAGS | {"section", "article", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "ul", "ol", "table", "nav", "header", "footer"}
SKIP_ANCESTOR_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "title", "nav", "header", "footer", "pre", "code", "script", "style"}
SKIP_CLASS_KEYWORDS = ("toc", "nav", "menu", "sidebar", "breadcrumb", "math", "mjx", "katex")

def has_skipped_context(tag):
    for node in [tag] + list(tag.parents):
        if node.name in SKIP_ANCESTOR_TAGS:
            return True
        classes = " ".join(node.get("class") or []).lower()
        tag_id = (node.get("id") or "").lower()
        if any(k in classes or k in tag_id for k in SKIP_CLASS_KEYWORDS):
            return True
    return False

def is_leaf_block(tag):
    return not any(child.name in ALL_BLOCK_TAGS for child in tag.find_all(ALL_BLOCK_TAGS))

def mask_protected_content(block_tag):
    original_inner_html = block_tag.decode_contents()
    placeholders = {}
    counter = 0

    for sub in list(block_tag.find_all(["code", "script", "style", "mjx-container", "svg", "span", "div"])):
        if block_tag not in sub.parents:
            continue
        classes = " ".join(sub.get("class") or []).lower()
        if sub.name not in ("span", "div") or "math" in classes or "katex" in classes:
            key = f"[[INLINE_{counter}]]"
            placeholders[key] = str(sub)
            sub.replace_with(key)
            counter += 1

    html_str = block_tag.decode_contents()
    math_pattern = re.compile(r'(\$\$[\s\S]*?\$\$|\$[^\$\n]+?\$|\\\[[\s\S]*?\\\]|\\\([\s\S]*?\\\))')

    def repl_math(match):
        nonlocal counter
        key = f"[[MATH_{counter}]]"
        placeholders[key] = match.group(0)
        counter += 1
        return key

    html_str = math_pattern.sub(repl_math, html_str)
    return original_inner_html, html_str, placeholders

def unmask_content(translated_str, placeholders):
    if not isinstance(translated_str, str):
        return None
    for key, original_html in placeholders.items():
        if key not in translated_str:
            return None
        translated_str = translated_str.replace(key, original_html)
    return translated_str

def translate_batch(batch_index, batch_items):
    global TOTAL_TOKENS_USED
    payload = [{"id": str(idx), "html": text} for idx, text in enumerate(batch_items)]
    prompt = json.dumps(payload, ensure_ascii=False)
    hit_429 = False

    for attempt in range(8):
        with MODEL_LOCK:
            active_models = [m for m in FLASH_MODELS if m not in DEAD_MODELS]
        if not active_models:
            break

        model_name = active_models[(batch_index + attempt) % len(active_models)]
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    response_mime_type="application/json",
                    response_schema=BatchResponse,
                    temperature=0.2,
                ),
            )
            usage = getattr(response, "usage_metadata", None)
            if usage and getattr(usage, "total_token_count", None):
                with TOKEN_LOCK:
                    TOTAL_TOKENS_USED += usage.total_token_count

            parsed = json.loads(response.text)
            result_map = {item["id"]: item["html"] for item in parsed.get("items", [])}
            return batch_index, result_map, True, False
        except Exception as e:
            err_msg = str(e)
            if "404" in err_msg or "NOT_FOUND" in err_msg:
                with MODEL_LOCK:
                    DEAD_MODELS.add(model_name)
                print(f"  [-] Loại bỏ model không khả dụng: {model_name}")
            elif "403" in err_msg or "PERMISSION_DENIED" in err_msg:
                print(f"\n[LỖI QUYỀN TRUY CẬP 403] Chi tiết từ Google:\n{err_msg}")
                os._exit(1)
            elif "503" in err_msg or "UNAVAILABLE" in err_msg:
                print(f"  [!] Lô {batch_index + 1}: {model_name} quá tải (503), chuyển model...")
                time.sleep(1)
            elif "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                hit_429 = True
                print(f"  [!] Lô {batch_index + 1}: {model_name} chạm giới hạn tốc độ/quota (429), nghỉ 8s...")
                time.sleep(8)
            else:
                print(f"  [!] Lô {batch_index + 1} thử lại ({model_name}): {err_msg[:75]}...")
                time.sleep(1.5)

    return batch_index, {}, False, hit_429

def process_file(filepath, progress_data, force=False):
    norm_path = os.path.normpath(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        raw_content = f.read()

    current_hash = compute_file_hash(raw_content)
    if not force and progress_data.get(norm_path) == current_hash:
        print(f"[Đã hoàn tất 100% - Bỏ qua] {norm_path}")
        return

    soup = BeautifulSoup(raw_content, "html.parser")
    items_to_translate = []
    skipped_vi_count = 0

    for tag in soup.find_all(TARGET_BLOCK_TAGS):
        if has_skipped_context(tag) or not is_leaf_block(tag):
            continue
        raw_text = tag.get_text(strip=True)
        min_len = 15 if tag.name == "div" else 3
        if not raw_text or len(raw_text) < min_len or not re.search(r'[a-z]{2,}', raw_text):
            continue

        original_inner_html, masked_html, placeholders = mask_protected_content(tag)
        if not force and is_block_already_vietnamese(masked_html):
            frag = BeautifulSoup(original_inner_html, "html.parser")
            tag.clear()
            for child in list(frag.contents):
                tag.append(child)
            skipped_vi_count += 1
            continue

        items_to_translate.append((tag, original_inner_html, masked_html, placeholders))

    if not items_to_translate:
        print(f"[Không còn đoạn tiếng Anh nào - Lưu tiến độ] {norm_path} (đã có {skipped_vi_count} đoạn tiếng Việt)")
        progress_data[norm_path] = current_hash
        save_progress(progress_data)
        return

    start_t = time.time()
    batches = [items_to_translate[i : i + BATCH_SIZE] for i in range(0, len(items_to_translate), BATCH_SIZE)]
    print(f"Đang dịch {norm_path}: {len(items_to_translate)} đoạn tiếng Anh (bỏ qua {skipped_vi_count} đoạn đã dịch) -> {len(batches)} lô...")

    results_by_batch = {}
    success_batches = 0
    any_429 = False

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(translate_batch, b_idx, [item[2] for item in batch])
            for b_idx, batch in enumerate(batches)
        ]
        for future in as_completed(futures):
            b_idx, translated_map, ok, hit_429 = future.result()
            results_by_batch[b_idx] = translated_map
            if ok:
                success_batches += 1
            if hit_429:
                any_429 = True

    if success_batches == 0 and any_429:
        print(f"\n[DỪNG KHẨN CẤP] Toàn bộ request đều bị từ chối (429). Tổng token đã dùng phiên này: {TOTAL_TOKENS_USED:,}")
        print("-> Đã hết hạn mức ngày của API Key. Hãy tạo API Key ở Project khác hoặc đợi reset rồi chạy lại.")
        sys.exit(1)

    for b_idx, batch in enumerate(batches):
        translated_map = results_by_batch.get(b_idx, {})
        for idx, (tag, original_inner_html, original_masked, placeholders) in enumerate(batch):
            trans_masked = translated_map.get(str(idx))
            final_html = unmask_content(trans_masked, placeholders) if trans_masked else None
            if not final_html:
                final_html = original_inner_html

            frag = BeautifulSoup(final_html, "html.parser")
            tag.clear()
            for child in list(frag.contents):
                tag.append(child)

    new_content = str(soup)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(new_content)

    if success_batches == len(batches):
        progress_data[norm_path] = compute_file_hash(new_content)
        save_progress(progress_data)
        print(f"  -> Hoàn tất 100% {norm_path} trong {time.time() - start_t:.1f}s | Tổng token phiên: {TOTAL_TOKENS_USED:,}")
    else:
        print(f"  -> Dịch được {success_batches}/{len(batches)} lô cho {norm_path}. Lần sau sẽ tự động dịch nốt các đoạn còn lại.")

if __name__ == "__main__":
    progress = load_progress()
    if len(sys.argv) > 1:
        process_file(sys.argv[1], progress, force=False)
        sys.exit(0)

    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in {".git", "node_modules", ".github", "_site"}]
        for file in files:
            if file.endswith(".html"):
                process_file(os.path.join(root, file), progress, force=False)