import copy
import unittest
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient
from huggingface_hub.errors import HfHubHTTPError

from server import create_app
from visitors import RECENT_LIMIT, VisitorStore


class MemoryStore(VisitorStore):
    def __init__(self, storage):
        super().__init__()
        self.storage = storage
        self.conflict = False

    def _read(self):
        return copy.deepcopy(self.storage), None

    def _write(self, data, snapshot):
        if self.conflict:
            self.conflict = False
            self.storage['visitors'] += 1
            self.storage['recent_ids'].append('concurrent-page')
            raise HfHubHTTPError('conflict', response=httpx.Response(
                409, request=httpx.Request('POST', 'https://example.invalid/commit')))
        self.storage.update(data)


class VisitorTests(unittest.TestCase):
    def setUp(self):
        self.storage = {'visitors': 0, 'recent_ids': [], 'started_at': 'test'}
        self.store = MemoryStore(self.storage)

    def test_retry_is_idempotent_and_new_store_reads_durable_total(self):
        first, second = str(uuid4()), str(uuid4())
        self.assertEqual(self.store.visit(first), 1)
        self.assertEqual(self.store.visit(first), 1)
        self.assertEqual(self.store.visit(second), 2)
        self.assertEqual(MemoryStore(self.storage).total(), 2)

    def test_conflict_reloads_other_visits_instead_of_overwriting(self):
        self.store.conflict = True
        self.assertEqual(self.store.visit(str(uuid4())), 2)
        self.assertIn('concurrent-page', self.storage['recent_ids'])

    def test_recent_ids_are_bounded_without_resetting_total(self):
        self.storage.update(visitors=10000, recent_ids=[str(i) for i in range(RECENT_LIMIT)])
        self.assertEqual(self.store.visit('new'), 10001)
        self.assertEqual(len(self.storage['recent_ids']), RECENT_LIMIT)
        self.assertNotIn('0', self.storage['recent_ids'])

    def test_get_is_read_only_and_post_returns_aggregate_only(self):
        with TestClient(create_app(visitor_store=self.store)) as client:
            self.assertEqual(client.get('/api/visitors').json(), {'visitors': 0})
            page = {'visit_id': str(uuid4()), 'message': 'must not be saved'}
            for _ in range(2):
                self.assertEqual(client.post('/api/visitors', json=page).json(), {'visitors': 1})
            self.assertEqual(client.get('/api/visitors').json(), {'visitors': 1})
            self.assertNotIn('must not be saved', str(self.storage))

    def test_invalid_visit_ids_are_rejected_before_writes(self):
        with TestClient(create_app(visitor_store=self.store)) as client:
            self.assertEqual(client.post('/api/visitors', json={'visit_id': 'invalid'}).status_code, 422)
        self.assertEqual(self.store.total(), 0)

    def test_storage_failure_is_503_not_a_fake_zero_or_secret(self):
        class Broken:
            def total(self):
                raise RuntimeError('secret')

            def visit(self, visit_id):
                raise RuntimeError('secret')
        with TestClient(create_app(visitor_store=Broken())) as client:
            for response in (client.get('/api/visitors'), client.post('/api/visitors', json={'visit_id': str(uuid4())})):
                self.assertEqual(response.status_code, 503)
                self.assertNotIn('secret', response.text)
