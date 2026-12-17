"""tools/export_public.py: the allowlist, the personal-string scan, the sync into the public repo and the release zip."""
from __future__ import annotations

import importlib.util
import posixpath
import re
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("export_public", ROOT / "tools" / "export_public.py")
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)


def test_allowlist_keeps_app_and_drops_research():
    files = ["sealed_lab/__init__.py", "sealed_lab/gui/assets/sealed_lab.ico", "tests/test_x.py", "scripts/a.py",
             "docs/builder_scoreboard/scoreboard.json", "docs/screenshots/pool_tab.png", "SPEC.md", "pyproject.toml",
             "uv.lock", "run_windows.bat", "apply_update.ps1", "README.md", ".github/workflows/release.yml", "tools/.export_deny.txt"]
    got = ex.selected(files)
    assert "sealed_lab/__init__.py" in got and "sealed_lab/gui/assets/sealed_lab.ico" in got and "uv.lock" in got
    assert ".github/workflows/release.yml" in got and "apply_update.ps1" in got
    assert not [f for f in got if f.startswith("docs/")]
    assert "SPEC.md" not in got and "tools/.export_deny.txt" not in got


def test_allowlist_has_the_linux_files():
    files = ["run_linux.sh", "setup/create_shortcuts.sh", "apply_update.sh", ".gitattributes", "apply_update.ps1", "other.sh",
             "create_shortcuts.sh"]
    assert ex.selected(files) == ["run_linux.sh", "setup/create_shortcuts.sh", "apply_update.sh", ".gitattributes", "apply_update.ps1"]


def test_scan_flags_real_user_folders_only(tmp_path):
    bob = "C:" + "\\Users\\" + "Bob"                     # put together here, so this file itself passes the scan
    (tmp_path / "a.py").write_text(f'P = r"{bob}\\Documents\\x"\nQ = "C:/Users/someone/Documents/y"\n', encoding="utf-8")
    (tmp_path / "b.md").write_text("mail me at friend@example.org\n", encoding="utf-8")
    (tmp_path / "c.zip").write_bytes(bob.encode())                            # archives are not scanned (images are: see test_audit_1124_security)
    pats = [re.compile(p, re.I) for p in ex.DENY_BUILTIN] + [re.compile("friend@example", re.I)]
    hits = ex.scan(["a.py", "b.md", "c.zip"], root=tmp_path, patterns=pats)
    assert len(hits) == 2
    assert hits[0].startswith("a.py:1:") and hits[1].startswith("b.md:1:")


def test_provisional_transfer_data_file_is_exported_and_has_no_personal_strings():
    """The provisional model's shipped data file (sealed_lab/data/) is on the allowlist and passes the scan (set codes and numbers only)."""
    rel = "sealed_lab/data/provisional_transfer.json"
    assert (ROOT / rel).is_file()
    assert ex.selected([rel, "sealed_lab/provisional.py"]) == [rel, "sealed_lab/provisional.py"]
    assert ex.scan([rel, "sealed_lab/provisional.py", "tests/test_provisional.py", "tests/test_gui_provisional.py"]) == []


def test_the_tracked_app_is_clean():
    """What would be published right now has no personal strings (built-in patterns + the local deny file, if any)."""
    if not any((p / ".git").exists() for p in (ROOT, *ROOT.parents)):
        pytest.skip("not a git checkout (e.g. an unzipped release)")
    assert ex.scan(ex.selected()) == []


def test_sync_mirrors_and_keeps_git(tmp_path, monkeypatch):
    src = tmp_path / "src"
    for rel in ("sealed_lab/__init__.py", "tools/public.gitignore", "README.md"):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(rel, encoding="utf-8")
    monkeypatch.setattr(ex, "ROOT", src)
    dest = tmp_path / "dest"
    (dest / ".git").mkdir(parents=True)
    (dest / ".git" / "HEAD").write_text("ref", encoding="utf-8")
    (dest / "old.py").write_text("stale", encoding="utf-8")
    (dest / "gone" / "x.py").parent.mkdir()
    (dest / "gone" / "x.py").write_text("stale", encoding="utf-8")
    (dest / ".venv").mkdir()
    (dest / ".venv" / "python.exe").write_text("untracked", encoding="utf-8")
    copied, removed = ex.sync(dest, ["sealed_lab/__init__.py", "tools/public.gitignore", "README.md"],
                              tracked=["old.py", "gone/x.py", "README.md"])
    assert (copied, removed) == (3, 2)
    assert (dest / ".venv" / "python.exe").exists() and not (dest / "gone").exists()
    assert (dest / ".gitignore").read_text(encoding="utf-8") == "tools/public.gitignore"
    assert (dest / ".git" / "HEAD").exists() and not (dest / "old.py").exists() and not (dest / "tools").exists()


def test_zip_layout_and_tag_check(tmp_path, monkeypatch):
    src = tmp_path / "src"
    for rel, text in (("sealed_lab/__init__.py", '__version__ = "1.2.3"\n'), ("pyproject.toml", "[project]\n"),
                      ("tests/test_a.py", ""), ("README.md", "hi")):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text(text, encoding="utf-8")
    monkeypatch.setattr(ex, "ROOT", src)
    rels = ["sealed_lab/__init__.py", "pyproject.toml", "tests/test_a.py", "README.md"]
    path = ex.build_zip(tmp_path / "dist", rels, tag="v1.2.3")
    assert path.name == "sealed_lab-1.2.3.zip"
    names = zipfile.ZipFile(path).namelist()
    assert sorted(names) == ["sealed_lab-1.2.3/README.md", "sealed_lab-1.2.3/pyproject.toml", "sealed_lab-1.2.3/sealed_lab/__init__.py"]
    with pytest.raises(SystemExit):
        ex.build_zip(tmp_path / "dist", rels, tag="v9.9.9")


def _zip_src(tmp_path, monkeypatch, sh_text="#!/usr/bin/env bash\necho hi\n"):
    src = tmp_path / "src"
    files = {"sealed_lab/__init__.py": '__version__ = "1.2.3"\n', "pyproject.toml": "[project]\n", "README.md": "hi",
             "run_linux.sh": sh_text, "apply_update.sh": sh_text, "setup/create_shortcuts.sh": sh_text, ".gitattributes": "*.sh text eol=lf\n"}
    for rel, text in files.items():
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_bytes(text.encode("utf-8"))
    monkeypatch.setattr(ex, "ROOT", src)
    return list(files)


def test_zip_shell_scripts_are_executable_and_lf(tmp_path, monkeypatch):
    rels = _zip_src(tmp_path, monkeypatch)
    path = ex.build_zip(tmp_path / "dist", rels)
    with zipfile.ZipFile(path) as z:
        assert "sealed_lab-1.2.3/.gitattributes" not in z.namelist()           # public repo root only, not in the zip
        for n in ("run_linux.sh", "apply_update.sh", "setup/create_shortcuts.sh"):
            info = z.getinfo(f"sealed_lab-1.2.3/{n}")
            assert (info.external_attr >> 16) == 0o100755
            assert b"\r" not in z.read(info)
        assert (z.getinfo("sealed_lab-1.2.3/README.md").external_attr >> 16) == 0o100644


def test_zip_refuses_crlf_shell_script(tmp_path, monkeypatch):
    rels = _zip_src(tmp_path, monkeypatch, sh_text="#!/usr/bin/env bash\r\necho hi\r\n")
    with pytest.raises(SystemExit, match="CRLF"):
        ex.build_zip(tmp_path / "dist", rels)


def test_getting_started_images_exist_are_used_and_exported():
    used: set[str] = set()
    for doc in ("README.md", "docs/GETTING_STARTED.md"):                # links are relative to the doc's own folder
        text = (ROOT / doc).read_text(encoding="utf-8")
        for link in re.findall(r"(?:src=[\"']|\]\()([^)\"'\s]+\.(?:png|gif))", text):
            used.add(posixpath.normpath(posixpath.join(posixpath.dirname(doc), link)))
    showcase_on_disk = {
        f"docs/showcase/{p.name}"
        for p in (ROOT / "docs" / "showcase").iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".gif"}
    }
    assert used, "README.md / GETTING_STARTED.md should link showcase pictures"
    assert showcase_on_disk and showcase_on_disk <= used   # every showcase picture is shown in the docs
    for rel in used:
        assert (ROOT / rel).is_file(), f"missing linked doc image: {rel}"
    check_files = sorted(used | showcase_on_disk | {"README.md", "docs/GETTING_STARTED.md"})
    assert set(ex.selected(check_files)) == set(check_files)


def test_public_gitignore_hides_no_exported_file(tmp_path):
    """Every file the export names explicitly (plus docs/showcase assets) must be committable in the public repo."""
    import shutil
    import subprocess
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    named = [ex.RENAME.get(p, p) for p in ex.ALLOW if not any(ch in p for ch in "*?[")]
    named = [p for p in named if p != ".gitignore"] + ["docs/showcase/sealed_builder.gif", "docs/showcase/sealed_builder.png"]
    for p in named:
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text("x", encoding="utf-8")
    src = ROOT / "tools" / "public.gitignore"          # dev repo; the public repo has it as its own .gitignore
    src = src if src.exists() else ROOT / ".gitignore"
    (tmp_path / ".gitignore").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    res = subprocess.run(["git", "check-ignore", *named], cwd=tmp_path, capture_output=True, text=True)
    assert res.stdout.split() == [], f"ignored in the public repo: {res.stdout.split()}"
    assert "docs/HOW_IT_WORKS.md" in named


# Installed copies (0.2.16 and older) take apply_update.* from the TOP of a new release and need pyproject.toml and the launcher there
# (sealed_lab/updater.py: launch_apply, can_self_update).  Moving any of these would break the in-app update for everyone.
TOP_FOR_OLD_UPDATERS = ("apply_update.ps1", "apply_update.sh", "run_windows.bat", "run_linux.sh", "pyproject.toml", "uv.lock")


def test_files_old_updaters_need_stay_at_the_top_and_are_exported():
    for name in TOP_FOR_OLD_UPDATERS:
        assert (ROOT / name).is_file(), name
    assert set(ex.selected(list(TOP_FOR_OLD_UPDATERS))) == set(TOP_FOR_OLD_UPDATERS)


def test_every_setup_file_the_scripts_call_exists_and_is_exported():
    called: set[str] = set()
    for name in ("run_windows.bat", "run_linux.sh", "apply_update.ps1", "apply_update.sh"):
        text = (ROOT / name).read_text(encoding="utf-8")
        called |= {m.replace("\\", "/") for m in re.findall(r"setup[\\/][\w.]+\.(?:ps1|sh|bat)", text)}
    assert called >= {"setup/get_uv.ps1", "setup/get_uv.sh", "setup/create_shortcuts.ps1", "setup/create_shortcuts.sh"}
    for rel in called:
        assert (ROOT / rel).is_file(), rel
    assert set(ex.selected(sorted(called))) == called
    for old in ("get_uv.ps1", "get_uv.sh", "create_shortcuts.ps1", "create_shortcuts.sh", "run_windows_cli.bat"):
        assert not (ROOT / old).exists(), f"{old} moved to setup/"


def test_doc_links_point_at_files_that_exist():
    for doc in ("README.md", *(f"docs/{n}.md" for n in ("GETTING_STARTED", "GUIDE", "CHANGELOG", "CONTRIBUTING", "DEVELOPING",
                                                       "SECURITY", "HOW_IT_WORKS"))):
        text = (ROOT / doc).read_text(encoding="utf-8")
        for link in re.findall(r"(?:\]\(|(?:src|href)=\")([^)\"\s]+)", text):
            path = link.partition("#")[0]
            if not path or re.match(r"^(https?|mailto):", path):
                continue
            assert (ROOT / posixpath.dirname(doc) / path).exists(), f"{doc}: broken link {link}"
