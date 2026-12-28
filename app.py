# =====================================================================
# Agentic ATS · Live Demo — chat-style agentic resume parser (with meters)
# Build: meters-v1
# =====================================================================
# Fixed config, minimal UI, full stage-by-stage RAM & timing meters.
# Every stage prints a JSON line to stdout (flush=True) so even if Cloud
# kills the container for RAM, the last line in Manage App -> Logs shows
# the exact step where RAM spiked.
# =====================================================================

from __future__ import annotations

import gc
import json
import os
import re
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import streamlit as st
from pydantic import BaseModel, Field

# Optional psutil (used for Windows RSS / peak_wset; safe if restricted)
try:
    import psutil

    _PROC = psutil.Process(os.getpid())
except Exception:
    psutil = None
    _PROC = None

# =====================================================================
# 1. CONFIG — update REPO_ID / GGUF_FILE to match your HF model repo
# =====================================================================
BUILD_TAG = "meters-v1"

# Default model settings (matches your deployed Live Demo config)
DEFAULT_HF_REPO = os.environ.get("ATS_HF_REPO", "Qwen/Qwen2.5-0.5B-Instruct-GGUF")
DEFAULT_GGUF_FILE = os.environ.get("ATS_GGUF_FILE", "qwen2.5-0.5b-instruct-q4_k_m.gguf")

N_CTX = 4096
N_THREADS = 2
N_BATCH = 128
MAX_RESUME_CHARS = 6000
MAX_EXTRACT_TOKENS = 384
MAX_JUDGE_TOKENS = 160
MAX_EXTRACT_RETRIES = 2

DEFAULT_JD = (
    "Machine Learning / AI Engineer role requiring Python, Machine Learning, "
    "Deep Learning, Data Structures, Probability & Statistics, and hands-on "
    "Data Science projects."
)

# Keep the prompt compact (matches the ~340-char style, easy to swap later
# to your fine-tuned dataset's exact system prompt).
EXTRACT_SYSTEM_PROMPT = (
    "You are a strict resume parser. Extract facts ONLY from the resume text "
    "into valid JSON with keys: name (person's full name, NEVER a city), "
    "top_skills (list of strings), years_experience (number), education "
    "(degree and school string), key_projects (list of strings), summary "
    "(1-2 sentence summary). Return JSON only, no markdown."
)

JUDGE_SYSTEM_PROMPT = (
    "Score how well this extracted candidate JSON matches the job description "
    "from 0 to 100. Reply with JSON only: {\"score\": <int>, \"reason\": \"<1 sentence>\"}."
)


class Profile(BaseModel):
    name: str = ""
    top_skills: List[str] = Field(default_factory=list)
    years_experience: float = 0.0
    education: str = ""
    key_projects: List[str] = Field(default_factory=list)
    summary: str = ""


# =====================================================================
# 2. METERS — RAM (current + peak high-water mark) & stage timers
# =====================================================================
def rss_mb() -> float:
    """Current resident memory (MB) of this Python process."""
    try:
        if _PROC is not None:
            return float(_PROC.memory_info().rss) / 1e6
    except Exception:
        pass
    try:
        import resource

        # Linux ru_maxrss is in KB (fallback only if psutil unavailable)
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


def peak_mb() -> float:
    """Highest RAM ever reached by this process since startup (high-water mark)."""
    try:
        if _PROC is not None:
            mi = _PROC.memory_info()
            # peak_wset on Windows, rss fallback on Linux
            val = getattr(mi, "peak_wset", mi.rss)
            return float(val) / 1e6
    except Exception:
        pass
    try:
        import resource

        if sys.platform == "win32":
            return rss_mb()
        # On Linux, ru_maxrss is the kernel-tracked high-water mark (KB)
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return rss_mb()


class RunMeter:
    """Records RAM + Peak RAM + timing at every stage of one resume run."""

    def __init__(self, source_name: str, journal_stdout: bool = True) -> None:
        self.source_name = source_name
        self.journal_stdout = journal_stdout
        self.t0 = time.perf_counter()
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.stages: List[Dict[str, Any]] = []
        self._last_rss = rss_mb()
        self._last_peak = peak_mb()

    def mark(self, stage: str, dt_s: Optional[float] = None, note: str = "") -> Dict[str, Any]:
        now_rss = rss_mb()
        now_peak = max(peak_mb(), now_rss, self._last_peak)
        delta_rss = round(now_rss - self._last_rss, 1)
        delta_peak = round(now_peak - self._last_peak, 1)
        elapsed = round(dt_s if dt_s is not None else (time.perf_counter() - self.t0), 3)

        rec = {
            "source": self.source_name,
            "stage": stage,
            "dt_s": elapsed,
            "rss_mb": round(now_rss, 1),
            "peak_mb": round(now_peak, 1),
            "delta_rss_mb": delta_rss,
            "delta_peak_mb": delta_peak,
            "note": note,
            "t": round(time.time(), 2),
        }
        self.stages.append(rec)
        self._last_rss = now_rss
        self._last_peak = now_peak

        if self.journal_stdout:
            print(
                json.dumps(
                    {
                        "event": "stage",
                        "build": BUILD_TAG,
                        "source": self.source_name,
                        "stage": stage,
                        "dt_s": elapsed,
                        "rss_mb": rec["rss_mb"],
                        "peak_mb": rec["peak_mb"],
                        "delta_peak_mb": delta_peak,
                        "note": note,
                    }
                ),
                flush=True,
            )
        return rec

    def measure(self, stage: str, fn: Callable[[], Any], note_fn: Optional[Callable[[Any], str]] = None) -> Any:
        ts = time.perf_counter()
        res = fn()
        dt = time.perf_counter() - ts
        note = note_fn(res) if note_fn else ""
        self.mark(stage, dt_s=dt, note=note)
        return res

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "build": BUILD_TAG,
            "started_at": self.started_at,
            "source": self.source_name,
            "final_rss_mb": round(rss_mb(), 1),
            "max_peak_mb": round(max((s["peak_mb"] for s in self.stages), default=peak_mb()), 1),
            "total_s": round(time.perf_counter() - self.t0, 3),
            "stages": self.stages,
        }


def get_meter_history() -> List[Dict[str, Any]]:
    hist = st.session_state.get("meter_history")
    if hist is None:
        hist = []
        st.session_state["meter_history"] = hist
    return hist


def record_boot_stage(stage: str, note: str = "") -> None:
    """Record a one-time startup baseline point into session meter history."""
    hist = get_meter_history()
    if not any(r.get("stage") == stage for r in hist):
        cur_rss = round(rss_mb(), 1)
        cur_peak = round(max(peak_mb(), cur_rss), 1)
        rec = {
            "source": "startup",
            "stage": stage,
            "dt_s": 0.0,
            "rss_mb": cur_rss,
            "peak_mb": cur_peak,
            "delta_rss_mb": 0.0,
            "delta_peak_mb": 0.0,
            "note": note,
            "t": round(time.time(), 2),
        }
        hist.append(rec)
        print(json.dumps({"event": "stage", "build": BUILD_TAG, **rec}), flush=True)


# =====================================================================
# 3. MODEL HOLDER — process-wide singleton + process-wide lock
# =====================================================================
def get_secret(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.environ.get(key, default)


class FakeStreamingLLM:
    """Built-in fake model to test all meters without downloading a 491 MB GGUF."""

    def __init__(self, simulated_prefill_s: float = 1.2, simulated_write_s: float = 0.5) -> None:
        self.simulated_prefill_s = simulated_prefill_s
        self.simulated_write_s = simulated_write_s
        self.n_tokens = 0
        self.logits_all = False
        self._scores_shape: Optional[Tuple[int, ...]] = None
        self._closed = False

    def tokenize(self, text: bytes, add_bos: bool = False) -> List[int]:
        approx_words = max(1, len(text) // 4)
        return [0] * approx_words

    def create_chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 256,
        stop: Optional[List[str]] = None,
        stream: bool = True,
    ):
        user_text = messages[-1]["content"] if messages else ""
        if "Score how well" in (messages[0]["content"] if messages else ""):
            payload = json.dumps(
                {"score": 78, "reason": "Strong ML/DL skill match; missing education and project details."}
            )
            prefill_s = min(0.15, self.simulated_prefill_s)
            write_s = min(0.15, self.simulated_write_s)
        elif "Return ONLY valid JSON" in user_text and "previous" in user_text.lower():
            payload = json.dumps(
                {
                    "name": "Aarav Sharma",
                    "top_skills": [
                        "Machine Learning",
                        "Deep Learning",
                        "Python",
                        "Probability & Statistics",
                        "Data Structures",
                    ],
                    "years_experience": 1.5,
                    "education": "B.Tech Computer Science, IIT Madras",
                    "key_projects": [
                        "Built a CPU-quantized resume parser using Qwen2.5-0.5B and llama.cpp",
                        "Designed an ATS scoring pipeline with strict Pydantic validation",
                    ],
                    "summary": "ML engineer with hands-on experience in deep learning, statistics, and production Python pipelines.",
                }
            )
            prefill_s = self.simulated_prefill_s * 0.6
            write_s = self.simulated_write_s
        else:
            payload = json.dumps(
                {
                    "name": "Aarav Sharma",
                    "top_skills": [
                        "Machine Learning",
                        "Deep Learning",
                        "Python",
                        "Probability & Statistics",
                        "Data Structures",
                    ],
                    "years_experience": 1.5,
                    "education": "B.Tech Computer Science, IIT Madras",
                    "key_projects": [
                        "Built a CPU-quantized resume parser using Qwen2.5-0.5B and llama.cpp",
                        "Designed an ATS scoring pipeline with strict Pydantic validation",
                    ],
                    "summary": "ML engineer with hands-on experience in deep learning, statistics, and production Python pipelines.",
                }
            )
            prefill_s = self.simulated_prefill_s
            write_s = self.simulated_write_s

        time.sleep(prefill_s)
        chunks = _chunk_text(payload, size=6)
        per_chunk = write_s / max(1, len(chunks))
        for ch in chunks:
            time.sleep(per_chunk)
            yield {"choices": [{"delta": {"content": ch}, "finish_reason": None}]}

    def close(self) -> None:
        self._closed = True


def _chunk_text(text: str, size: int = 6) -> List[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


class ModelHolder:
    """Single shared model instance + single process-wide lock across all tabs."""

    def __init__(self) -> None:
        self.llm: Any = None
        self.meta: Dict[str, Any] = {}
        self.lock = threading.Lock()

    def status(self) -> str:
        if self.llm is None:
            return "asleep (0 MB model RAM)"
        if self.meta.get("fake"):
            return "awake (fake test model)"
        return "awake"

    def ensure_loaded(
        self,
        meter: RunMeter,
        use_fake: bool = False,
        verbose_load: bool = False,
        fake_prefill_s: float = 1.2,
    ) -> Tuple[Any, Dict[str, Any]]:
        if self.llm is not None and bool(self.meta.get("fake")) == bool(use_fake):
            meter.mark("model_ready", dt_s=0.0, note=f"already awake ({self.status()})")
            return self.llm, self.meta

        # Free old model if switching between fake and real
        if self.llm is not None:
            self._close_locked()

        t0 = time.perf_counter()
        if use_fake:
            llm = FakeStreamingLLM(simulated_prefill_s=fake_prefill_s, simulated_write_s=0.45)
            meta = {"fake": True, "repo": "fake-local", "file": "stub", "load_s": round(time.perf_counter() - t0, 3)}
            self.llm = llm
            self.meta = meta
            meter.mark("model_load", dt_s=meta["load_s"], note="fake test model ready (no download)")
            return self.llm, self.meta

        from huggingface_hub import hf_hub_download
        from llama_cpp import Llama

        repo = get_secret("ATS_HF_REPO", DEFAULT_HF_REPO)
        fname = get_secret("ATS_GGUF_FILE", DEFAULT_GGUF_FILE)
        hf_token = get_secret("HF_TOKEN", "") or None

        td = time.perf_counter()
        path = hf_hub_download(repo_id=repo, filename=fname, token=hf_token)
        dl_s = time.perf_counter() - td
        disk_mb = round(os.path.getsize(path) / 1e6, 1) if os.path.exists(path) else 0.0
        meter.mark("model_download", dt_s=dl_s, note=f"{disk_mb} MB file ({fname})")

        tl = time.perf_counter()
        # logits_all=False keeps memory bounded (avoids giant n_ctx x vocab float array)
        llm = Llama(
            model_path=path,
            n_ctx=N_CTX,
            n_threads=N_THREADS,
            n_batch=N_BATCH,
            logits_all=False,
            verbose=verbose_load,
        )
        load_s = time.perf_counter() - tl

        # Safe diagnostic check for scores/logits allocation without triggering one
        scores_info = "not allocated (good)"
        raw_scores = getattr(llm, "_scores", None)
        if raw_scores is not None and hasattr(raw_scores, "shape"):
            scores_info = f"shape={tuple(raw_scores.shape)}"

        meta = {
            "fake": False,
            "repo": repo,
            "file": fname,
            "path": path,
            "file_mb": disk_mb,
            "load_s": round(load_s, 3),
            "n_ctx": N_CTX,
            "n_threads": N_THREADS,
            "logits_all": False,
            "scores_info": scores_info,
        }
        self.llm = llm
        self.meta = meta
        meter.mark(
            "model_load",
            dt_s=load_s,
            note=f"ctx={N_CTX}, thr={N_THREADS}, logits_all=False, scores={scores_info}",
        )
        return self.llm, self.meta

    def _close_locked(self) -> None:
        if self.llm is not None:
            try:
                self.llm.close()
            except Exception:
                pass
            self.llm = None
            self.meta = {}
            gc.collect()

    def unload(self, meter: Optional[RunMeter] = None) -> Tuple[bool, str]:
        if not self.lock.acquire(blocking=False):
            return False, "Model is busy right now — wait a few seconds and try unloading again."
        try:
            before_rss = rss_mb()
            before_peak = peak_mb()
            self._close_locked()
            after_rss = rss_mb()
            freed = round(before_rss - after_rss, 1)
            msg = f"Model unloaded. RAM: {before_rss:.0f} -> {after_rss:.0f} MB (freed ~{max(0.0, freed):.0f} MB; peak stays {max(before_peak, after_rss):.0f} MB)."
            if meter is not None:
                meter.mark("model_unload", dt_s=0.0, note=msg)
            else:
                print(
                    json.dumps(
                        {
                            "event": "stage",
                            "build": BUILD_TAG,
                            "stage": "model_unload",
                            "rss_mb": round(after_rss, 1),
                            "peak_mb": round(max(before_peak, after_rss), 1),
                            "note": msg,
                        }
                    ),
                    flush=True,
                )
            return True, msg
        finally:
            self.lock.release()


@st.cache_resource(show_spinner=False)
def get_holder() -> ModelHolder:
    return ModelHolder()


# =====================================================================
# 4. HELPERS — PDF, clean/cap, streaming extract, strict validation, judge
# =====================================================================
def extract_pdf_text(pdf_bytes: bytes) -> Tuple[str, str]:
    """Read text from PDF using PyMuPDF (sort=True fixes two-column scrambling)."""
    import fitz  # PyMuPDF

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: List[str] = []
    used_sort = True
    try:
        for page in doc:
            try:
                pages.append(page.get_text("text", sort=True))
            except TypeError:
                used_sort = False
                pages.append(page.get_text("text"))
    finally:
        doc.close()
    text = "\n".join(pages)
    return text, f"pages={len(pages)}, sort={used_sort}"


def clean_and_cap(text: str, max_chars: int = MAX_RESUME_CHARS) -> Tuple[str, int, bool]:
    cleaned = re.sub(r"[ \t]+", " ", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    truncated = len(cleaned) > max_chars
    if truncated:
        cleaned = cleaned[:max_chars]
    return cleaned, len(cleaned), truncated


def _extract_json_object(raw: str) -> Dict[str, Any]:
    """Extract the first JSON object from raw model output."""
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object braces found")
    return json.loads(s[start : end + 1])


def _profile_field_names() -> List[str]:
    return list(getattr(Profile, "model_fields", getattr(Profile, "__fields__", {})).keys())


def _validate_profile_model(data: Dict[str, Any]) -> Profile:
    if hasattr(Profile, "model_validate"):
        return Profile.model_validate(data)
    return Profile.parse_obj(data)  # type: ignore[attr-defined]


def _profile_to_dict(prof: Profile) -> Dict[str, Any]:
    if hasattr(prof, "model_dump"):
        return prof.model_dump()
    return prof.dict()  # type: ignore[attr-defined]


def evaluate_profile_strict(raw_text: str) -> Dict[str, Any]:
    """Report BOTH schema validity AND how many of the 6 fields are actually filled."""
    try:
        data = _extract_json_object(raw_text)
    except Exception as exc:
        return {
            "schema_ok": False,
            "fields_filled": 0,
            "fields_total": 6,
            "missing_fields": _profile_field_names(),
            "warnings": [],
            "profile": None,
            "raw_dict": None,
            "error": f"JSON parse failed: {exc}",
        }

    try:
        prof = _validate_profile_model(data)
    except Exception as exc:
        return {
            "schema_ok": False,
            "fields_filled": 0,
            "fields_total": 6,
            "missing_fields": _profile_field_names(),
            "warnings": [],
            "profile": None,
            "raw_dict": None,
            "error": f"Schema mismatch: {exc}",
        }

    checks = {
        "name": bool(prof.name.strip()),
        "top_skills": len(prof.top_skills) > 0,
        "years_experience": prof.years_experience > 0,
        "education": bool(prof.education.strip()),
        "key_projects": len(prof.key_projects) > 0,
        "summary": bool(prof.summary.strip()),
    }
    filled = sum(1 for v in checks.values() if v)
    missing = [k for k, ok in checks.items() if not ok]
    warnings: List[str] = []
    if prof.name.strip() and "," not in prof.name and len(prof.name.split()) == 1:
        warnings.append(f"Single-word name '{prof.name}' — check if a city was picked instead of a person.")
    if filled <= 2:
        warnings.append(f"Only {filled}/6 fields filled — schema passed because empty defaults are allowed.")

    return {
        "schema_ok": True,
        "fields_filled": filled,
        "fields_total": 6,
        "missing_fields": missing,
        "warnings": warnings,
        "profile": prof,
        "raw_dict": _profile_to_dict(prof),
        "error": "",
    }


def timed_streaming_chat(
    llm: Any,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float = 0.0,
    stop: Optional[List[str]] = None,
    on_first_token: Optional[Callable[[float], None]] = None,
) -> Dict[str, Any]:
    """Stream chat completion and split Read-resume (prefill) vs Write-JSON time."""
    t_start = time.perf_counter()
    t_first_token: Optional[float] = None
    pieces: List[str] = []
    chunk_count = 0
    usage: Dict[str, Any] = {}

    stream = llm.create_chat_completion(
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stop=stop,
        stream=True,
    )
    for chunk in stream:
        if isinstance(chunk, dict) and chunk.get("usage"):
            usage = chunk["usage"]
        choices = chunk.get("choices") if isinstance(chunk, dict) else None
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        piece = delta.get("content")
        if piece:
            if t_first_token is None:
                t_first_token = time.perf_counter() - t_start
                if on_first_token is not None:
                    on_first_token(t_first_token)
            pieces.append(piece)
            chunk_count += 1

    t_total = time.perf_counter() - t_start
    if t_first_token is None:
        t_first_token = t_total

    read_s = t_first_token
    write_s = max(0.0, t_total - read_s)
    text = "".join(pieces)

    # Token counts (use exact usage if returned; else tokenize prompt / count streamed tokens)
    prompt_tokens = usage.get("prompt_tokens")
    prompt_tok_exact = prompt_tokens is not None
    if prompt_tokens is None:
        try:
            joined = "\n".join(m.get("content", "") for m in messages)
            prompt_tokens = len(llm.tokenize(joined.encode("utf-8"), add_bos=False))
        except Exception:
            prompt_tokens = max(1, len(" ".join(m.get("content", "") for m in messages)) // 4)

    completion_tokens = usage.get("completion_tokens")
    comp_tok_exact = completion_tokens is not None
    if completion_tokens is None:
        completion_tokens = chunk_count

    tok_per_s = round(completion_tokens / write_s, 1) if write_s > 0.01 and completion_tokens > 0 else 0.0
    return {
        "text": text,
        "total_s": round(t_total, 3),
        "read_s": round(read_s, 3),
        "write_s": round(write_s, 3),
        "prompt_tokens": int(prompt_tokens),
        "prompt_tok_exact": prompt_tok_exact,
        "completion_tokens": int(completion_tokens),
        "comp_tok_exact": comp_tok_exact,
        "tok_per_s": tok_per_s,
    }


def judge_candidate(
    llm: Any,
    profile_dict: Dict[str, Any],
    jd_text: str,
    meter: RunMeter,
) -> Dict[str, Any]:
    """Score candidate via Groq if GROQ_API_KEY is set, else honest local 0.5B self-judge."""
    groq_key = get_secret("GROQ_API_KEY", "").strip()
    user_msg = f"Job Description:\n{jd_text}\n\nCandidate JSON:\n{json.dumps(profile_dict)}"

    if groq_key:
        t0 = time.perf_counter()
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(
                {
                    "model": get_secret("GROQ_MODEL", "llama-3.1-8b-instant"),
                    "temperature": 0.0,
                    "max_tokens": MAX_JUDGE_TOKENS,
                    "messages": [
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                }
            ).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {groq_key}",
                "Content-Type": "application/json",
                "User-Agent": "AgenticATS-Demo/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            raw = body["choices"][0]["message"]["content"]
            parsed = _extract_json_object(raw)
            meter.mark("judge", dt_s=dt, note="groq hosted master")
            return {
                "score": int(parsed.get("score", 0)),
                "reason": str(parsed.get("reason", "")),
                "judge_mode": "groq master LLM",
                "dt_s": round(dt, 3),
            }
        except Exception as exc:
            meter.mark("judge_groq_fallback", dt_s=time.perf_counter() - t0, note=f"Groq failed: {exc}")

    # Fallback: local worker model (explicitly labeled as demo self-judge)
    res = timed_streaming_chat(
        llm,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=MAX_JUDGE_TOKENS,
        temperature=0.0,
    )
    score, reason = 0, "Could not parse judge output"
    try:
        parsed = _extract_json_object(res["text"])
        score = int(parsed.get("score", 0))
        reason = str(parsed.get("reason", ""))
    except Exception:
        reason = res["text"][:200]

    meter.mark(
        "judge",
        dt_s=res["total_s"],
        note=f"local demo self-judge (read={res['read_s']}s, write={res['write_s']}s, {res['tok_per_s']} tok/s)",
    )
    return {
        "score": score,
        "reason": reason,
        "judge_mode": "local 0.5B self-judge (demo only — set GROQ_API_KEY for master LLM)",
        "dt_s": res["total_s"],
        "read_s": res["read_s"],
        "write_s": res["write_s"],
    }


def run_agent_pipeline(
    holder: ModelHolder,
    source_name: str,
    pdf_bytes: Optional[bytes],
    raw_text_input: Optional[str],
    jd_text: str,
    use_fake: bool = False,
    verbose_load: bool = False,
    fake_prefill_s: float = 1.2,
    on_first_token: Optional[Callable[[float], None]] = None,
) -> Dict[str, Any]:
    """Full metered pipeline: acquire lock -> load -> parse -> clean -> extract(retry) -> validate -> judge."""
    meter = RunMeter(source_name=source_name)
    meter.mark("start", dt_s=0.0, note=f"source={source_name}, mode={'fake' if use_fake else 'local-gguf'}")

    if not holder.lock.acquire(blocking=False):
        meter.mark("blocked", dt_s=0.0, note="another session is currently running the model")
        return {
            "ok": False,
            "busy": True,
            "error": "Another tab/session is running the model right now. Wait a few seconds and try again.",
            "meter": meter.summary_dict(),
        }

    try:
        # Stage: Load model
        llm, model_meta = holder.ensure_loaded(
            meter=meter,
            use_fake=use_fake,
            verbose_load=verbose_load,
            fake_prefill_s=fake_prefill_s,
        )

        # Stage: Parse PDF (includes lazy import fitz on first call so RAM jump shows up!)
        if pdf_bytes is not None:
            raw_text, pdf_note = meter.measure(
                "pdf_parse",
                lambda: extract_pdf_text(pdf_bytes),
                note_fn=lambda r: f"raw_chars={len(r[0])}, {r[1]}",
            )
        else:
            raw_text = raw_text_input or ""
            meter.mark("pdf_parse", dt_s=0.0, note=f"raw_chars={len(raw_text)} (plain text)")

        # Stage: Clean & cap
        cleaned, capped_len, truncated = meter.measure(
            "clean_and_cap",
            lambda: clean_and_cap(raw_text, MAX_RESUME_CHARS),
            note_fn=lambda r: f"cleaned={r[1]} chars, truncated={r[2]}",
        )

        # Stage: Extract + Validate retry loop
        attempts: List[Dict[str, Any]] = []
        eval_res: Optional[Dict[str, Any]] = None
        raw_output = ""
        reminder = ""

        for attempt_idx in range(1, MAX_EXTRACT_RETRIES + 2):
            user_prompt = (
                f"Resume text:\n{cleaned}\n\n"
                f"{reminder}"
                "Return ONLY valid JSON matching the required keys."
            )
            messages = [
                {"role": "system", "content": EXTRACT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            llm_res = timed_streaming_chat(
                llm,
                messages=messages,
                max_tokens=MAX_EXTRACT_TOKENS,
                temperature=0.0,
                on_first_token=on_first_token if attempt_idx == 1 else None,
            )
            raw_output = llm_res["text"]

            val_t0 = time.perf_counter()
            eval_res = evaluate_profile_strict(raw_output)
            val_dt = time.perf_counter() - val_t0

            att_summary = {
                "attempt": attempt_idx,
                **llm_res,
                "schema_ok": eval_res["schema_ok"],
                "fields_filled": eval_res["fields_filled"],
                "fields_total": eval_res["fields_total"],
                "missing_fields": eval_res["missing_fields"],
                "warnings": eval_res.get("warnings", []),
                "error": eval_res["error"],
            }
            attempts.append(att_summary)

            meter.mark(
                f"extract_attempt_{attempt_idx}",
                dt_s=llm_res["total_s"],
                note=(
                    f"read={llm_res['read_s']}s, write={llm_res['write_s']}s, "
                    f"prompt_tok={llm_res['prompt_tokens']}, out_tok={llm_res['completion_tokens']}, "
                    f"{llm_res['tok_per_s']} tok/s"
                ),
            )
            meter.mark(
                f"validate_attempt_{attempt_idx}",
                dt_s=val_dt,
                note=(
                    f"schema_ok={eval_res['schema_ok']}, "
                    f"filled={eval_res['fields_filled']}/{eval_res['fields_total']}"
                    + (f", err={eval_res['error']}" if eval_res["error"] else "")
                ),
            )

            if eval_res["schema_ok"]:
                break

            reminder = f"Your previous output was invalid JSON ({eval_res['error']}). Fix it. "

        # Stage: Judge (only if schema parsed)
        judge_res = None
        if eval_res and eval_res["schema_ok"] and eval_res.get("raw_dict") is not None:
            judge_res = judge_candidate(llm, eval_res["raw_dict"], jd_text, meter)
        else:
            meter.mark("judge", dt_s=0.0, note="skipped (extraction did not produce valid JSON)")

        total_s = round(time.perf_counter() - meter.t0, 3)
        meter.mark("done", dt_s=total_s, note=f"attempts={len(attempts)}, total={total_s}s")

        return {
            "ok": True,
            "busy": False,
            "source": source_name,
            "raw_chars": len(raw_text),
            "cleaned_chars": capped_len,
            "truncated": truncated,
            "cleaned_preview": cleaned[:600],
            "model_meta": model_meta,
            "attempts": attempts,
            "validation": eval_res,
            "raw_output": raw_output,
            "judge": judge_res,
            "total_s": total_s,
            "meter": meter.summary_dict(),
        }
    finally:
        holder.lock.release()


# =====================================================================
# 5. UI — live sidebar meters + chat-style trace
# =====================================================================
def render_sidebar_meters(holder: ModelHolder) -> Tuple[bool, bool, float]:
    st.sidebar.header("📊 Live Meters")
    st.sidebar.caption(f"Build `{BUILD_TAG}` · shows exactly where RAM & seconds go")

    cur_ram = rss_mb()
    hi_ram = max(peak_mb(), cur_ram)
    c1, c2 = st.sidebar.columns(2)
    c1.metric("RAM Now", f"{cur_ram:.0f} MB")
    c2.metric("Peak RAM", f"{hi_ram:.0f} MB")
    st.sidebar.caption(f"Model: **{holder.status()}**")

    # Quick test controls (collapsed so main sidebar stays clean)
    with st.sidebar.expander("⚙️ Meter test options", expanded=False):
        use_fake = st.toggle(
            "Use fake model (test meters fast)",
            value=False,
            help="Runs the entire pipeline with a tiny fake model so you can verify all meters in ~2 seconds without downloading 491 MB.",
        )
        verbose_load = st.toggle(
            "Verbose llama.cpp load log",
            value=False,
            help="Turn on once to inspect KV cache & model load lines in terminal/Cloud logs.",
        )
        fake_prefill_s = st.slider(
            "Fake model read delay (s)",
            min_value=0.2,
            max_value=3.0,
            value=1.2,
            step=0.2,
            disabled=not use_fake,
        )

    # Action buttons
    b1, b2 = st.sidebar.columns(2)
    if b1.button("Unload model", use_container_width=True):
        ok, msg = holder.unload()
        if ok:
            st.sidebar.success(msg)
        else:
            st.sidebar.warning(msg)

    if b2.button("Clear meters", use_container_width=True):
        st.session_state["meter_history"] = []
        record_boot_stage("app_ready", note="meters cleared")
        st.rerun()

    # Stage-by-stage RAM & Time table
    history = get_meter_history()
    st.sidebar.subheader("Step-by-step log")
    if not history:
        st.sidebar.info("Run a resume to see RAM & time after every step.")
    else:
        rows = [
            {
                "Step": r["stage"],
                "Time (s)": r["dt_s"],
                "RAM (MB)": r["rss_mb"],
                "Peak (MB)": r["peak_mb"],
                "Peak Jump": f"{r['delta_peak_mb']:+.1f}",
                "Note": r["note"],
            }
            for r in history[-30:]
        ]
        st.sidebar.dataframe(rows, use_container_width=True, hide_index=True)
        st.sidebar.download_button(
            "Download meter log (JSON)",
            data=json.dumps(history, indent=2),
            file_name="ats_meter_log.json",
            mime="application/json",
            use_container_width=True,
        )

    return use_fake, verbose_load, fake_prefill_s


def render_result(res: Dict[str, Any]) -> None:
    if not res.get("ok"):
        st.warning(res.get("error", "Run failed."))
        return

    val = res["validation"] or {}
    prof = val.get("profile")
    judge = res.get("judge") or {}
    attempts = res.get("attempts") or []
    first_att = attempts[0] if attempts else {}

    # Top summary card
    score = judge.get("score", "—")
    title_name = prof.name if (prof and prof.name.strip()) else "(name missing)"
    st.markdown(f"### {title_name} — **{score}/100**")

    if judge.get("reason"):
        st.markdown(f"*{judge['reason']}*")

    if prof:
        st.markdown(
            f"**Experience:** {prof.years_experience} yrs · "
            f"**Education:** {prof.education or '—'} · "
            f"**Top skills:** {', '.join(prof.top_skills) or '—'} · "
            f"**Projects extracted:** {len(prof.key_projects)}"
        )
        if prof.summary:
            st.markdown(f"**Summary:** {prof.summary}")

    # Validation banner: honest split between Schema Valid and Fields Filled
    filled = val.get("fields_filled", 0)
    total_f = val.get("fields_total", 6)
    missing = val.get("missing_fields", [])
    if not val.get("schema_ok"):
        st.error(f"Schema INVALID ❌ — {val.get('error', 'parse error')}")
    elif filled < total_f:
        st.warning(
            f"Schema valid ✅ · Fields filled: **{filled}/{total_f}** ⚠️ "
            f"(empty: {', '.join(missing)})"
        )
    else:
        st.success(f"Schema valid ✅ · Fields filled: **{filled}/{total_f}**")

    for w in val.get("warnings", []):
        st.caption(f"⚠️ {w}")

    # Where did the time go? (plain-English 4-part breakdown)
    pdf_s = next((s["dt_s"] for s in res["meter"]["stages"] if s["stage"] == "pdf_parse"), 0.0)
    clean_s = next((s["dt_s"] for s in res["meter"]["stages"] if s["stage"] == "clean_and_cap"), 0.0)
    read_s = first_att.get("read_s", 0.0)
    write_s = first_att.get("write_s", 0.0)
    judge_s = judge.get("dt_s", 0.0)
    peak_all = res["meter"]["max_peak_mb"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("1. PDF + Clean", f"{pdf_s + clean_s:.2f} s")
    m2.metric("2. Read resume (wait)", f"{read_s:.2f} s")
    m3.metric("3. Write JSON", f"{write_s:.2f} s", f"{first_att.get('tok_per_s', 0)} tok/s")
    m4.metric("4. Judge", f"{judge_s:.2f} s", f"Peak {peak_all:.0f} MB")

    # Detailed step-by-step RAM + time table for this run
    with st.expander("📊 Step-by-step RAM & timing meters", expanded=True):
        stage_rows = [
            {
                "Step": s["stage"],
                "Time (s)": s["dt_s"],
                "RAM Now (MB)": s["rss_mb"],
                "Peak RAM (MB)": s["peak_mb"],
                "Peak Jump (MB)": f"{s['delta_peak_mb']:+.1f}",
                "Details": s["note"],
            }
            for s in res["meter"]["stages"]
        ]
        st.dataframe(stage_rows, use_container_width=True, hide_index=True)

    # Agent trace + first 600 chars preview (to check PDF column scrambling)
    with st.expander("🛰 Agent trace & first 600 chars seen by model", expanded=False):
        st.code(
            "\n".join(
                [
                    f"build: {BUILD_TAG}",
                    f"source: {res['source']}",
                    f"raw chars: {res['raw_chars']} -> cleaned+capped: {res['cleaned_chars']} (truncated={res['truncated']})",
                    f"model: {'fake test model' if res['model_meta'].get('fake') else res['model_meta'].get('file', 'gguf')}",
                    f"attempts: {len(attempts)} (attempt 1: read={read_s}s, write={write_s}s, "
                    f"prompt_tok={first_att.get('prompt_tokens', 0)}, out_tok={first_att.get('completion_tokens', 0)})",
                    f"validate: schema_ok={val.get('schema_ok')}, filled={filled}/{total_f}",
                    f"judge: {judge.get('judge_mode', '—')} -> {score}/100",
                    f"peak RAM: {peak_all:.1f} MB",
                ]
            ),
            language="text",
        )
        st.markdown("**First 600 characters extracted from the PDF (what the model actually saw):**")
        st.text(res["cleaned_preview"] or "(empty)")

    # Extracted JSON output
    if val.get("schema_ok") and val.get("raw_dict") is not None:
        st.json(val["raw_dict"])
    else:
        st.markdown("**Raw model output (failed JSON parse):**")
        st.code(res.get("raw_output", ""), language="text")


def main() -> None:
    st.set_page_config(page_title="Agentic ATS · Live Demo (Meters)", page_icon="📊", layout="wide")
    record_boot_stage("app_ready", note="streamlit + pydantic + psutil imported")

    st.title("🧪 Agentic ATS · Live Demo")
    st.caption(
        f"Build `{BUILD_TAG}` · Instrumented with step-by-step RAM (current + peak) and Read-vs-Write timing meters."
    )

    holder = get_holder()
    use_fake, verbose_load, fake_prefill_s = render_sidebar_meters(holder)

    # Input controls
    uploaded = st.file_uploader("Upload a resume PDF", type=["pdf"])
    local_template = os.path.exists("template.pdf")
    source_choice = None
    if uploaded is not None:
        source_choice = uploaded.name
        pdf_bytes: Optional[bytes] = uploaded.getvalue()
        raw_text_input = None
    elif local_template:
        use_local = st.checkbox("Use local `template.pdf` found in app folder", value=True)
        if use_local:
            source_choice = "template.pdf"
            with open("template.pdf", "rb") as f:
                pdf_bytes = f.read()
            raw_text_input = None
        else:
            pdf_bytes = None
            raw_text_input = None
    else:
        pdf_bytes = None
        raw_text_input = None

    jd_text = st.text_area("Job Description", value=DEFAULT_JD, height=100)

    run_disabled = (pdf_bytes is None and raw_text_input is None)
    if st.button("▶ Run Agent (with Meters)", type="primary", disabled=run_disabled):
        status_box = st.status("Starting metered run...", expanded=True)
        live_slot = status_box.empty()

        def _on_first_token(read_s: float) -> None:
            live_slot.info(f"Model finished reading resume in **{read_s:.2f}s** — now writing JSON...")

        res = run_agent_pipeline(
            holder=holder,
            source_name=source_choice or "resume.pdf",
            pdf_bytes=pdf_bytes,
            raw_text_input=raw_text_input,
            jd_text=jd_text,
            use_fake=use_fake,
            verbose_load=verbose_load,
            fake_prefill_s=fake_prefill_s,
            on_first_token=_on_first_token,
        )
        get_meter_history().extend(res["meter"]["stages"])
        status_box.update(
            label=f"Done in {res.get('total_s', 0):.2f}s · Peak RAM {res['meter']['max_peak_mb']:.0f} MB",
            state="complete" if res.get("ok") else "error",
        )
        st.session_state["last_result"] = res
        st.rerun()

    if "last_result" in st.session_state:
        st.divider()
        render_result(st.session_state["last_result"])


if __name__ == "__main__":
    main()
