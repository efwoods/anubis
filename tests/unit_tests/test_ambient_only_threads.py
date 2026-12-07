"""A thread holding only hidden ambient observations is not a conversation to list."""


def _thread(thread_id: str, **thread_metadata) -> dict:
    return {"thread_id": thread_id, "metadata": {"thread_metadata": thread_metadata}}


def test_a_thread_of_only_ambient_observations_is_left_out_of_the_listing():
    from src.api.webapp import _without_ambient_only_threads

    threads = [
        _thread("looked-only", ambient_only=True),
        _thread("spoken-to", ambient_only=False),
        _thread("predates-the-stamp"),
        {"thread_id": "no-metadata"},
    ]
    listed = [thread["thread_id"] for thread in _without_ambient_only_threads(threads)]
    assert listed == ["spoken-to", "predates-the-stamp", "no-metadata"]


def test_only_a_turn_a_reader_can_see_clears_the_stamp():
    from src.api.webapp import AMBIENT_ONLY_THREAD_KEY, _thread_metadata_updates

    arguments = dict(
        user_id="user-1",
        assistant_id="avatar-1",
        thread_id="abc-123",
        conversation_title_value=None,
    )
    assert AMBIENT_ONLY_THREAD_KEY not in _thread_metadata_updates(**arguments)
    assert (
        _thread_metadata_updates(**arguments, visible_turn=True)[AMBIENT_ONLY_THREAD_KEY]
        is False
    )
