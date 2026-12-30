"""Contributor, citation and README consistency checks."""
import json
from pathlib import Path
from runpy import run_path

import pytest

from maria import CQEDCalculator, CQEDConfig
from maria.utils import output
from maria.version import __version__


def test_release_authorship():
    import yaml

    root = Path(__file__).resolve().parents[1]
    cff = yaml.safe_load((root / "CITATION.cff").read_text(encoding="utf-8"))
    zenodo = json.loads((root / ".zenodo.json").read_text(encoding="utf-8"))
    assert cff["version"] == __version__
    assert cff["title"] == zenodo["title"]
    names, bibtex, creators = [], [], []
    for person in cff["authors"]:
        first, last = person["given-names"], person["family-names"]
        suffix = person.get("name-suffix")
        full = " ".join(filter(None, (first, last, suffix)))
        names.append("Jay Foley" if full == "Jonathan J. Foley IV" else full)
        bibtex.append(", ".join(filter(None, (last, suffix, first))))
        creator = {"name": ", ".join(filter(None, (last, first, suffix)))}
        if "orcid" in person:
            creator["orcid"] = person["orcid"].removeprefix("https://orcid.org/")
        creators.append(creator)
    assert names == output._credits()["contributors"]
    assert creators == zenodo["creators"]
    readme = (root / "README.md").read_text(encoding="utf-8")
    entry = readme.split("@software{maria,", 1)[1].split("```", 1)[0]
    assert "{" + " and ".join(bibtex) + "}" in " ".join(entry.split())


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(output, "_startup_banner_shown", False)
    monkeypatch.setattr(output, "_methods_shown", set())
    monkeypatch.setattr(output, "_verbosity", output.Verbosity.NORMAL)
    return tmp_path / "maria.bibtex"


def test_readme_matches_package_data():
    root = Path(__file__).resolve().parents[1]
    render = run_path(str(root / "docs/update_credits.py"))["render"]
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert readme == render(readme), "Run python docs/update_credits.py"
    credits = output._credits()
    for method in credits["methods"].values():
        assert set(method["developers"]) <= set(credits["contributors"])


def test_method_credits(session, capsys):
    output.method_banner("scf_gradient")
    assert not session.exists()
    printed = capsys.readouterr().out
    names = ", ".join(output._credits()["contributors"])
    assert names in " ".join(printed.split())
    assert "Ruby Manderna, Peyton Roden, Nam Vu, Jay Foley" in printed
    keys = dict(cis="MF_JCP_2022_1", casci="VMB_JCTC_2024_1", casscf="VAM_JCTC_2025_1",
                casscf_gradient="VF_ChemRxiv_2026_1", sapt0="ACS_ChemRxiv_2026_1")
    for method, key in keys.items():
        output.method_banner(method)
        output.method_banner(method)
        printed = capsys.readouterr().out
        assert printed.count("@article{" + key + ",") == 1
        assert "abstract =" not in printed
        assert ", ".join(output._credits()["methods"][method]["developers"]) in printed
        assert session.read_text(encoding="utf-8").count(key) == 1
    assert session.read_text(encoding="utf-8").count("abstract =") == 2


def test_existing_bibliography_and_directory_change(session, monkeypatch, capsys):
    existing = "@article{MF_JCP_2022_1, title = {Custom title}}"
    session.write_text(existing)
    output.method_banner("cis")
    assert session.read_text() == existing
    capsys.readouterr()
    other = session.parent / "scan"
    other.mkdir()
    monkeypatch.chdir(other)
    output.method_banner("cis")
    assert "MF_JCP_2022_1" in (other / session.name).read_text()
    assert not capsys.readouterr().out


def test_unwritable_bibliography(session, capsys):
    session.mkdir()
    output.method_banner("cis")
    assert "Could not save MF_JCP_2022_1" in capsys.readouterr().out


H2 = """0 1
H 0 0 0
H 0 0 0.74
symmetry c1
no_com
no_reorient
"""


def calculator(quiet):
    return CQEDCalculator(config=CQEDConfig(
        lambda_vector=(0., 0., 0.01), omega=0.1, density_fitting=False,
        psi4_options={"basis": "sto-3g", "scf_type": "pk"}, quiet=quiet,
    ))


def test_cis_calculation(session, capsys):
    calculator(True).cis(H2, solver="dense")
    assert not session.exists()
    calculator(False).cis(H2, solver="dense")
    assert "Jonathan McTague, Jay Foley" in capsys.readouterr().out
    assert "MF_JCP_2022_1" in session.read_text()


def test_gradient_calculation(session, capsys):
    calculator(False).energy_and_gradient(H2)
    assert "Ruby Manderna, Peyton Roden, Nam Vu, Jay Foley" in capsys.readouterr().out
    assert not session.exists()


def test_sapt_calculation(session, capsys):
    import psi4

    dimer = psi4.geometry("""0 1
    He 0 0 0
    --
    0 1
    He 0 0 2
    symmetry c1
    no_com
    no_reorient
    """)
    calc = calculator(False)
    calc.psi4_options = {"basis": "6-31g", "scf_type": "pk"}
    calc.sapt0_components(dimer, integral_backend="full_eri")
    assert "Key developers  |  Kenny Ampoh, Jay Foley" in capsys.readouterr().out
    assert "ACS_ChemRxiv_2026_1" in session.read_text()


def test_correlated_calculations(session):
    pytest.importorskip("maria_qed_native")
    space = dict(active_electrons=2, active_orbitals=2)
    calculator(True).casscf(H2, **space).gradient()
    assert not session.exists()
    calc = calculator(False)
    calc.casci(H2, **space)
    job = calc.casscf(H2, **space)
    assert "VF_ChemRxiv_2026_1" not in session.read_text()
    job.gradient()
    assert session.read_text().count("@article") == 3
