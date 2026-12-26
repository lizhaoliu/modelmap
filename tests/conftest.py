import pytest


@pytest.fixture(autouse=True)
def no_commit_lookups(monkeypatch):
    """extract_graph asks the Hub which commit a revision is; tests name repos
    that do not exist. hubio.commit_of itself is tested in test_hub_quota.py."""
    monkeypatch.setattr("modelmap.extract.commit_of", lambda repo, revision="main", token=None: revision)
