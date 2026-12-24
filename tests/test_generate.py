from generate import pieces


class Bytes:
    """A tokenizer with one token per byte."""
    def decode(self, tokens):
        return bytes(tokens).decode(errors="replace")


def test_split_characters_are_shown_whole():
    answer = []
    assert list(pieces(Bytes(), "a\u00e9b".encode(), answer)) == ["a", "\u00e9", "b"]
    assert len(answer) == 4


def test_an_answer_that_ends_inside_a_character_is_shown_to_its_end():
    # An unfinished character also hides the finished text before it, if both come from one token.
    assert "".join(pieces(Bytes(), "a\u00e9".encode()[:2], [])) == "a\ufffd"
