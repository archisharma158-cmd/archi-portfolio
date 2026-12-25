import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

ALLOWED_EXTENSIONS = {".md", ".markdown", ".txt", ".json", ".pdf"}
IGNORED_FILENAMES = {"readme.md"}  # docs folder README is instructions, not personal bio


@dataclass
class RawDocument:
    doc_id: str
    title: str
    content: str
    file_path: str
    file_hash: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def _parse_frontmatter(text: str) -> tuple[Dict[str, Any], str]:
    """Parse lightweight YAML-like frontmatter without external YAML dependency."""
    match = re.match(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n(.*)$", text, re.S)
    if not match:
        return {}, text

    raw_meta, body = match.group(1), match.group(2)
    meta: Dict[str, Any] = {}
    for line in raw_meta.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if value.lower() in {"null", "none", "~", ""}:
            meta[key] = None
        elif value.startswith("[") and value.endswith("]"):
            try:
                meta[key] = json.loads(value)
            except json.JSONDecodeError:
                items = [i.strip().strip('"').strip("'") for i in value[1:-1].split(",") if i.strip()]
                meta[key] = items
        elif (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
            meta[key] = value[1:-1]
        else:
            meta[key] = value
    return meta, body.strip()


def _infer_category(path: Path) -> str:
    parts = {p.lower() for p in path.parts}
    for cat in ("profile", "education", "research", "projects", "documents"):
        if cat in parts:
            return "project" if cat == "projects" else cat
    return "general"


def _format_project_json(item: Dict[str, Any]) -> str:
    lines = [
        f"# {item.get('name', 'Project')}",
        f"Category: {item.get('category', 'project')} ({item.get('tier', 'general')})",
        f"Summary: {item.get('summary', '')}",
        f"Role type: {item.get('role_type', 'unspecified')}",
        f"Archi's individual contribution: {item.get('individual_contribution', 'Not specified')}",
        f"Team info: {item.get('team_info', 'Not specified')}",
    ]
    techs = item.get("technologies") or []
    if techs:
        lines.append("Technologies: " + ", ".join(str(t) for t in techs))
    metrics = item.get("metrics") or []
    if metrics:
        lines.append("Verified metrics/outcomes: " + "; ".join(str(m) for m in metrics))
    links = item.get("links") or {}
    if isinstance(links, dict) and links:
        link_lines = [f"- {k}: {v}" for k, v in links.items() if v]
        lines.append("Links:\n" + "\n".join(link_lines))
    return "\n".join(lines)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: List[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"[Page {idx}]\n{extracted}")
    return "\n\n".join(pages)


def load_file(path: Path, base_dir: Path) -> List[RawDocument]:
    if not path.is_file() or path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return []

    rel = path.relative_to(base_dir).as_posix()
    ext = path.suffix.lower()
    raw_bytes = path.read_bytes()
    file_hash = hashlib.sha256(raw_bytes).hexdigest()

    if ext == ".json":
        data = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        # Special handling for project catalog lists so each project is indexed cleanly with metadata
        if isinstance(data, list) and all(isinstance(x, dict) and "name" in x for x in data):
            docs: List[RawDocument] = []
            for item in data:
                pid = str(item.get("id") or re.sub(r"[^a-z0-9]+", "-", item["name"].lower()).strip("-"))
                content = _format_project_json(item)
                docs.append(
                    RawDocument(
                        doc_id=f"project:{pid}",
                        title=item["name"],
                        content=content,
                        file_path=rel,
                        file_hash=sha256_text(content),
                        metadata={
                            "title": item["name"],
                            "category": item.get("category", "project"),
                            "project": item["name"],
                            "project_id": pid,
                            "tier": item.get("tier", "general"),
                            "role_type": item.get("role_type", "unspecified"),
                            "technologies": item.get("technologies", []),
                            "date": str(item.get("date", "")),
                            "source": item.get("source") or f"file:{rel}",
                            "links": item.get("links", {}),
                        },
                    )
                )
            return docs

        pretty = json.dumps(data, indent=2, ensure_ascii=False)
        return [
            RawDocument(
                doc_id=f"file:{rel}",
                title=path.stem.replace("_", " ").replace("-", " ").title(),
                content=pretty,
                file_path=rel,
                file_hash=file_hash,
                metadata={
                    "title": path.stem.replace("_", " ").replace("-", " ").title(),
                    "category": _infer_category(path),
                    "project": None,
                    "source": f"file:{rel}",
                    "role_type": "unspecified",
                },
            )
        ]

    if ext == ".pdf":
        text = _read_pdf(path)
        if not text.strip():
            return []
        title = path.stem.replace("_", " ").replace("-", " ").title()
        return [
            RawDocument(
                doc_id=f"file:{rel}",
                title=title,
                content=text,
                file_path=rel,
                file_hash=file_hash,
                metadata={
                    "title": title,
                    "category": _infer_category(path),
                    "project": None,
                    "source": f"pdf:{rel}",
                    "role_type": "unspecified",
                },
            )
        ]

    # Markdown / TXT
    text = raw_bytes.decode("utf-8", errors="replace")
    meta, body = _parse_frontmatter(text)
    if not body.strip():
        return []
    doc_id = str(meta.get("id") or f"file:{rel}")
    title = str(meta.get("title") or path.stem.replace("_", " ").replace("-", " ").title())
    category = str(meta.get("category") or _infer_category(path))
    full_meta = {
        "title": title,
        "category": category,
        "project": meta.get("project"),
        "date": str(meta.get("date") or ""),
        "source": str(meta.get("source") or f"file:{rel}"),
        "role_type": str(meta.get("role_type") or "unspecified"),
        "tags": meta.get("tags") if isinstance(meta.get("tags"), list) else [],
        "file_path": rel,
    }
    return [
        RawDocument(
            doc_id=doc_id,
            title=title,
            content=body,
            file_path=rel,
            file_hash=file_hash,
            metadata=full_meta,
        )
    ]


def load_all_documents(data_dir: Path) -> List[RawDocument]:
    if not data_dir.exists():
        return []
    docs: List[RawDocument] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        if path.name.lower() in IGNORED_FILENAMES and "documents" in {p.lower() for p in path.parts}:
            continue
        try:
            docs.extend(load_file(path, data_dir))
        except Exception as exc:
            # Skip malformed individual files without taking down indexing
            print(f"[loader] Warning: failed to load {path}: {exc}")
    return docs


def load_projects_catalog(data_dir: Path) -> List[Dict[str, Any]]:
    catalog_path = data_dir / "projects" / "projects.json"
    if not catalog_path.is_file():
        return []
    try:
        data = json.loads(catalog_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data
    except Exception as exc:
        print(f"[loader] Warning: failed to load projects.json: {exc}")
    return []


def safe_resolve_upload_path(upload_dir: Path, filename: str) -> Optional[Path]:
    """Prevent path traversal when saving admin-uploaded knowledge files."""
    clean_name = Path(filename).name
    clean_name = re.sub(r"[^A-Za-z0-9._ -]+", "_", clean_name).strip(" ._")
    if not clean_name:
        return None
    suffix = Path(clean_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return None
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = (upload_dir / clean_name).resolve()
    if upload_dir.resolve() not in target.parents:
        return None
    return target
