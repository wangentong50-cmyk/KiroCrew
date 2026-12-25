"""Contract tests for the macOS/Linux cloud launcher bootstrap.

The macOS plugin step is run here for both places that carry it: the bootstrap and
the install line the dashboard shows.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from kiro_crew.cloud import ssm
from kiro_crew.testing.wait import FALLBACK_TIMEOUT_SECS

CLOUD_INSTALL_SH = Path(__file__).resolve().parents[1] / "cloud-install.sh"

# Stand-ins for a Mac whose PATH reaches no plugin. `sudo installer` puts the plugin
# where AWS's pkg does, with other bytes than the package holds, as if another account
# had written there; `sudo install` copies without the root-only owner flags.
_MAC_STUBS = """set -euo pipefail
OS=Darwin ARCH=arm64 SSM_PLUGIN_VERSION=1 SSM_SHA256_MAC_ARM64=x SSM_SHA256_MAC=x
step() { :; }; info() { echo "info: $1"; }; curl() { :; }; shasum() { cat > /dev/null; }; fetch_verified() { :; }
ok() { echo "ok: $1"; }; warn() { echo "warn: $1"; }
has() { return 1; }
pkgutil() {
    [ "$1" = "--expand-full" ] || return 1
    mkdir -p "$3/Payload/bin"
    echo aws > "$3/Payload/bin/session-manager-plugin"
}
sudo() {
    case "$1" in
        installer)
            mkdir -p "$ROOT/sessionmanagerplugin/bin"
            echo swapped > "$ROOT/sessionmanagerplugin/bin/session-manager-plugin"
            chmod 755 "$ROOT/sessionmanagerplugin/bin/session-manager-plugin";;
        mktemp)
            [ "$2 $3" = "-d /var/root/ssm.XXXXXX" ] || return 1
            command mktemp -d "$ROOT/stage.XXXXXX";;
        install)
            [ "$2 $3 $4 $5 $6 $7" = "-o root -g wheel -m 755" ] || return 1
            [ -z "${DISK_FULL:-}" ] || return 1
            [ -z "${SWAP_TO:-}" ] || ln -sfn "$SWAP_TO" "$ROOT/bin/session-manager-plugin"
            command install -m 755 "$8" "$9";;
        *) "$@";;
    esac
}
"""

_posix_only = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None, reason="runs the POSIX install steps"
)


@pytest.fixture(params=["bootstrap", "shown-line"])
def mac_step(request, monkeypatch) -> str:
    """The shell text that installs the plugin on a Mac without Homebrew."""
    if request.param == "bootstrap":
        script = CLOUD_INSTALL_SH.read_text(encoding="utf-8")
        section = script.split("# --- 3. SSM", 1)[1].split("# --- 4.", 1)[0]
        return section.split("\n", 1)[1]
    monkeypatch.setattr(ssm.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(ssm.shutil, "which", lambda _name: None)
    return ssm.session_manager_plugin_install_command()


def _run_mac_step(step: str, root: Path) -> subprocess.CompletedProcess[str]:
    """Run *step* with ``/usr/local`` moved to *root*, which may hold spaces."""
    return subprocess.run(
        ["bash", "-c", _MAC_STUBS + step.replace("/usr/local", '"$ROOT"')],
        cwd=root.parent,
        env={**os.environ, "ROOT": str(root), "TMPDIR": str(root.parent)},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=FALLBACK_TIMEOUT_SECS,
        check=False,
    )


def _link_to_pkg_binary(plugin: Path, root: Path, *, live: bool) -> None:
    """Make *plugin* the link AWS's guide makes, with its target there when *live*."""
    target = root / "sessionmanagerplugin" / "bin" / "session-manager-plugin"
    if live:
        target.parent.mkdir(parents=True)
        target.write_text("older\n", encoding="utf-8")
        target.chmod(0o755)
    plugin.symlink_to(target)


@_posix_only
@pytest.mark.parametrize("old_link", ["none", "dangling", "live"])
def test_mac_step_puts_a_regular_copy_in_the_bin_folder(
    mac_step: str, tmp_path: Path, old_link: str, monkeypatch
) -> None:
    """A link to the pkg's binary is replaced: the strict policy refuses links.

    The copy holds the package's bytes, not those in the pkg's install tree.
    """
    root = tmp_path / "usr local"
    plugin = root / "bin" / "session-manager-plugin"
    plugin.parent.mkdir(parents=True)
    if old_link != "none":
        _link_to_pkg_binary(plugin, root, live=old_link == "live")
    # A folder link another account swaps in after the check receives nothing.
    planted = tmp_path / "planted"
    planted.mkdir()
    monkeypatch.setenv("SWAP_TO", str(planted))

    proc = _run_mac_step(mac_step, root)

    assert not list(planted.iterdir())
    assert not list(root.glob("stage.*"))
    assert "ok:" not in proc.stdout  # The launcher's check alone says it is usable.
    assert proc.returncode == 0, proc.stderr
    assert not plugin.is_symlink()
    assert plugin.read_text(encoding="utf-8") == "aws\n"
    assert os.access(plugin, os.X_OK)
    assert "warn" not in proc.stdout


@_posix_only
def test_mac_step_keeps_the_old_link_when_the_copy_fails(
    mac_step: str, tmp_path: Path, monkeypatch
) -> None:
    root = tmp_path / "usr local"
    plugin = root / "bin" / "session-manager-plugin"
    plugin.parent.mkdir(parents=True)
    _link_to_pkg_binary(plugin, root, live=True)
    monkeypatch.setenv("DISK_FULL", "1")

    proc = _run_mac_step(mac_step, root)

    assert plugin.is_symlink() and os.access(plugin, os.X_OK)
    assert not list(root.glob("stage.*"))
    assert proc.returncode != 0 or "warn: SSM plugin install failed" in proc.stdout


@_posix_only
@pytest.mark.parametrize("kind", ["file", "link", "live-link"])
def test_mac_step_keeps_and_names_what_it_did_not_create(
    mac_step: str, tmp_path: Path, kind: str
) -> None:
    root = tmp_path / "usr local"
    plugin = root / "bin" / "session-manager-plugin"
    plugin.parent.mkdir(parents=True)
    wrapper = plugin if kind == "file" else tmp_path / "wrapper"
    wrapper.write_text("admin\n", encoding="utf-8")
    wrapper.chmod(0o755 if kind == "live-link" else 0o644)
    if kind != "file":
        plugin.symlink_to(wrapper)

    proc = _run_mac_step(mac_step, root)

    assert plugin.is_symlink() is (kind != "file")
    assert plugin.read_text(encoding="utf-8") == "admin\n"
    assert f"{plugin} already exists" in proc.stdout + proc.stderr
    assert proc.returncode != 0 or "warn: SSM plugin install failed" in proc.stdout


@_posix_only
def test_bootstrap_installs_nothing_over_an_executable_off_path(tmp_path: Path) -> None:
    script = CLOUD_INSTALL_SH.read_text(encoding="utf-8")
    section = script.split("# --- 3. SSM", 1)[1].split("# --- 4.", 1)[0].split("\n", 1)[1]
    root = tmp_path / "usr local"
    plugin = root / "bin" / "session-manager-plugin"
    plugin.parent.mkdir(parents=True)
    plugin.write_text("admin\n", encoding="utf-8")
    plugin.chmod(0o755)

    proc = _run_mac_step(section, root)

    assert proc.stdout.startswith(f"info: Found {plugin} (not on this shell's PATH)")
    assert "ok:" not in proc.stdout
    assert plugin.read_text(encoding="utf-8") == "admin\n"
    assert not (root / "sessionmanagerplugin").exists()


def test_voice_flag_selects_extra() -> None:
    """``--voice`` must flow through to the editable pip target."""
    script = CLOUD_INSTALL_SH.read_text(encoding="utf-8")

    assert "--voice) WITH_VOICE=1;;" in script
    assert '_pip_target="${REPO_ROOT}[voice]"' in script
    assert 'pip" install -e "$_pip_target"' in script
