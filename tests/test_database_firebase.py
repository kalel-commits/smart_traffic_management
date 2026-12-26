"""
Tests for database.py's Firestore CRUD logic against a fake in-memory Firestore
client. This project has no real Firebase project to test against in CI/this
environment, but that's exactly what monkeypatching `database.get_db` proves:
the CRUD logic itself (collection/document calls, field names, id handling)
is correct independent of whichever real Firestore project it's pointed at.
"""
import pytest

import database


class FakeDocSnapshot:
    def __init__(self, data, doc_id=None):
        self._data = data
        self.exists = data is not None
        self.id = doc_id

    def to_dict(self):
        return dict(self._data) if self._data is not None else None


class FakeDocRef:
    def __init__(self, collection, doc_id):
        self._collection = collection
        self.id = doc_id

    def update(self, fields):
        self._collection._docs[self.id].update(fields)

    def get(self):
        return FakeDocSnapshot(self._collection._docs.get(self.id))

    def delete(self):
        self._collection._docs.pop(self.id, None)


class FakeCollection:
    def __init__(self):
        self._docs = {}
        self._next_id = 1

    def add(self, data):
        doc_id = f"doc{self._next_id}"
        self._next_id += 1
        self._docs[doc_id] = dict(data)
        return (None, FakeDocRef(self, doc_id))

    def document(self, doc_id):
        return FakeDocRef(self, doc_id)

    def stream(self):
        for doc_id, data in self._docs.items():
            yield FakeDocSnapshot(data, doc_id=doc_id)


class FakeFirestoreClient:
    def __init__(self):
        self._collections = {}

    def collection(self, name):
        return self._collections.setdefault(name, FakeCollection())


@pytest.fixture()
def fake_db(monkeypatch):
    client = FakeFirestoreClient()
    monkeypatch.setattr(database, "_db", client)
    monkeypatch.setattr(database, "get_db", lambda: client)
    return client


class TestRoadCrud:
    def test_add_road_returns_a_document_id(self, fake_db):
        road_id = database.add_road("Lane 1", green_time=30, vehicle_count=0,
                                     capacity=1000, total_time=300,
                                     has_emergency_vehicle=False, file_path="lane1.mp4")
        assert isinstance(road_id, str)
        assert road_id

    def test_update_and_get_vehicle_count_round_trip(self, fake_db):
        road_id = database.add_road("Lane 1", 30, 0, 1000, 300, False)
        database.update_vehicle_count(road_id, 12)
        assert database.get_vehicle_count(road_id) == 12

    def test_update_and_get_green_time_round_trip(self, fake_db):
        road_id = database.add_road("Lane 1", 30, 0, 1000, 300, False)
        database.update_green_time(road_id, 55)
        assert database.get_green_time(road_id) == 55

    def test_update_and_get_emergency_flag_round_trip(self, fake_db):
        road_id = database.add_road("Lane 1", 30, 0, 1000, 300, False)
        assert database.get_hasEmergencyVehicle(road_id) is False
        database.update_hasEmergencyVehicle(road_id, True)
        assert database.get_hasEmergencyVehicle(road_id) is True

    def test_get_all_roads_lists_added_roads(self, fake_db):
        database.add_road("Lane 1", 30, 0, 1000, 300, False)
        database.add_road("Lane 2", 30, 0, 1000, 300, False)
        roads = database.get_all_roads()
        assert len(roads) == 2
        names = {r["name"] for r in roads}
        assert names == {"Lane 1", "Lane 2"}

    def test_delete_road_removes_it(self, fake_db):
        road_id = database.add_road("Lane 1", 30, 0, 1000, 300, False)
        database.delete_road(road_id)
        assert database.get_name(road_id) is None

    def test_get_on_nonexistent_road_returns_none(self, fake_db):
        assert database.get_vehicle_count("does-not-exist") is None
