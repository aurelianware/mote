from mote import free_replies


def test_the_list_in_the_app_is_up_to_date():
    assert free_replies.TARGET.read_text() == free_replies.source(), "run python -m mote.free_replies"
