"""
Static compatibility check between backend WebSocket emits and frontend listeners.
This is what would have caught the pre-existing bug where app.js listened for a
'traffic_update' event that backend/app.py never emitted.
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_PY = os.path.join(ROOT, "backend", "app.py")
APP_JS = os.path.join(ROOT, "frontend", "app.js")

EMIT_PATTERN = re.compile(r"socketio\.emit\(\s*['\"]([\w_]+)['\"]")
LISTEN_PATTERN = re.compile(r"socket\.on\(\s*['\"]([\w_]+)['\"]")

# Events Socket.IO itself defines that don't need a matching emit/listener pair.
BUILTIN_EVENTS = {"connect", "disconnect", "connect_error"}


def _read(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def backend_emitted_events():
    return set(EMIT_PATTERN.findall(_read(APP_PY)))


def frontend_listened_events():
    return set(LISTEN_PATTERN.findall(_read(APP_JS)))


class TestEventCompatibility:
    def test_every_backend_emit_has_a_frontend_listener(self):
        emitted = backend_emitted_events()
        listened = frontend_listened_events()
        missing = emitted - listened - BUILTIN_EVENTS
        assert not missing, f"backend emits these events but app.js never listens for them: {missing}"

    def test_every_frontend_listener_has_a_backend_emitter(self):
        emitted = backend_emitted_events()
        listened = frontend_listened_events()
        dead_listeners = listened - emitted - BUILTIN_EVENTS
        assert not dead_listeners, f"app.js listens for events backend never emits: {dead_listeners}"

    def test_key_events_present_on_both_sides(self):
        emitted = backend_emitted_events()
        listened = frontend_listened_events()
        for event in ("analysis_update", "traffic_data", "system_log"):
            assert event in emitted, f"backend no longer emits '{event}'"
            assert event in listened, f"frontend no longer listens for '{event}'"
