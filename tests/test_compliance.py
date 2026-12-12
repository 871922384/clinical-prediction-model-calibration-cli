import ast
import csv
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".cff", ".txt", ".json"}
SKIP_PARTS = {".git", "build", "dist", "__pycache__", ".venv"}

BANNED_PATTERNS = [
    r"\bimpact factor\b",
    r"\bjournal citation reports?\b",
    r"\bJCR\b",
    r"\bClarivate\b",
    r"\bSCI-?Hub\b",
    r"\bCAS\b[^.\n]{0,40}\bquartile\b",
    r"\bpaywall\b",
    r"\bguarantee[ds]?\b",
    r"\bprescrib\w*",
    r"\bmedical advice\b",
    r"\bclinical advice\b",
    r"\bdiagnose\b",
    "中科院",
]

URL_PATTERN = re.compile(r"https://(?:[A-Za-z0-9-]+\.)*jikeyan\.cn[^\s)>\"',]*")


def repo_files():
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_PARTS for part in path.parts):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            if path == Path(__file__).resolve():
                continue
            yield path


class TextComplianceTests(unittest.TestCase):
    def test_no_banned_claims(self):
        hits = []
        for path in repo_files():
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for pattern in BANNED_PATTERNS:
                for match in re.finditer(pattern, text, flags=re.IGNORECASE):
                    hits.append(f"{path.relative_to(ROOT)}: {match.group(0)}")
        self.assertEqual(hits, [])

    def test_required_links_present(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for url in (
            "https://jikeyan.cn/en/tools/",
            "https://global.jikeyan.cn/en/mesh/",
            "https://jikeyan.cn/download/",
            "https://github.com/871922384/jikeyan-research-mcp",
            "https://github.com/871922384/clinical-research-latex-templates",
        ):
            self.assertIn(url, readme)

    def test_jikeyan_links_exist_in_sitemap(self):
        configured = os.environ.get("JIKEYAN_SITEMAP_DIR")
        if not configured:
            self.skipTest("set JIKEYAN_SITEMAP_DIR to run the link gate")
        sitemap_dir = Path(configured)
        if not sitemap_dir.is_dir():
            self.skipTest("configured jikeyan sitemap directory does not exist")
        known = set()
        for sitemap in sitemap_dir.glob("sitemap-*.xml"):
            known.update(
                re.findall(r"<loc>([^<]+)</loc>", sitemap.read_text(encoding="utf-8"))
            )
        missing = []
        for path in repo_files():
            text = path.read_text(encoding="utf-8")
            for url in URL_PATTERN.findall(text):
                if "global.jikeyan.cn" in url:
                    continue
                if url not in known:
                    missing.append(url)
        self.assertEqual(sorted(set(missing)), [])

    def test_no_absolute_local_paths_in_docs(self):
        for name in ("README.md", "docs/r-crosscheck.md", "examples/README.md"):
            path = ROOT / name
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(
                re.search(r"(?:/Users/|[A-Za-z]:\\\\Users\\\\)", text),
                f"{name} contains an absolute user path",
            )


class DependencyTests(unittest.TestCase):
    def test_pyproject_declares_no_dependencies(self):
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("dependencies = []", text)
        self.assertIn('build-backend = "setuptools.build_meta"', text)

    def test_source_imports_are_stdlib_only(self):
        allowed = set(sys.stdlib_module_names)
        offenders = []
        for path in (ROOT / "src").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top not in allowed:
                            offenders.append(f"{path.name}: {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        continue
                    top = (node.module or "").split(".")[0]
                    if top and top not in allowed:
                        offenders.append(f"{path.name}: {node.module}")
        self.assertEqual(offenders, [])

    def test_no_plotting_dependency_imports(self):
        for path in (ROOT / "src").rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            for module in ("matplotlib", "numpy", "scipy", "pandas", "cairo"):
                self.assertNotRegex(text, rf"^\s*(import|from)\s+{module}\b")


class ExampleDataTests(unittest.TestCase):
    def test_example_ids_are_synthetic(self):
        with (ROOT / "examples" / "predcal_synthetic.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertGreater(len(rows), 100)
        for row in rows:
            self.assertTrue(row["record_id"].startswith("SYN-"))
            self.assertIn(row["y"], {"0", "1"})
            for column in ("p_old", "p_new", "p_true"):
                value = float(row[column])
                self.assertGreater(value, 0.0)
                self.assertLess(value, 1.0)

    def test_example_has_both_outcomes(self):
        with (ROOT / "examples" / "predcal_synthetic.csv").open(encoding="utf-8") as handle:
            outcomes = {row["y"] for row in csv.DictReader(handle)}
        self.assertEqual(outcomes, {"0", "1"})


class RepoMetadataTests(unittest.TestCase):
    def test_license_is_mit(self):
        text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", text)
        self.assertIn("WITHOUT WARRANTY", text)

    def test_ci_matrix_versions(self):
        text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        for version in ('"3.10"', '"3.11"', '"3.12"'):
            self.assertIn(version, text)

    def test_ci_builds_wheel_and_smokes_cli(self):
        text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        self.assertIn("python -m build --wheel", text)
        self.assertIn("clinical-predcal --version", text)

    def test_citation_version_matches_package(self):
        from clinical_predcal_cli import __version__

        text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn(f'version: "{__version__}"', text)


if __name__ == "__main__":
    unittest.main()
