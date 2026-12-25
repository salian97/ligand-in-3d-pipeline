"""A boolean setting must reject what it does not understand.

`as_bool` returned True for a short list of spellings and False for
everything else, so a value it had never heard of was not an error -- it was
`False`. There is no way for a user to tell that apart from a deliberate
"off", and the two boolean settings in this project both make that expensive:

  GENERATE_CONFORMERS defaults True, so `LN3DP_GENERATE_CONFORMERS=y`
  silently turns a whole stage off.

  MATERIALIZE_INPUTS defaults False, so a misspelt attempt to switch it on
  silently does nothing -- and that one is already the subject of D-60.

A typo should stop the run while someone is still watching, not change what it
computes. `_from_text` already turns a ValueError from a cast into a
ConfigError naming the setting and the offending text, so raising is all that
is needed for a good message.
"""

import unittest

from ln3d_pipeline.config.sources import ConfigError, as_bool


class AsBoolTest(unittest.TestCase):

    TRUE = ["1", "true", "TRUE", "True", "yes", "YES", "y", "Y", "on", "t",
            " true ", "ON"]
    FALSE = ["0", "false", "FALSE", "False", "no", "NO", "n", "N", "off", "f",
             " false ", "OFF", ""]

    def test_the_usual_true_spellings(self):
        for text in self.TRUE:
            with self.subTest(value=text):
                self.assertIs(as_bool(text), True)

    def test_the_usual_false_spellings(self):
        for text in self.FALSE:
            with self.subTest(value=text):
                self.assertIs(as_bool(text), False)

    def test_y_is_true_rather_than_silently_false(self):
        """The spelling from the defect report. It used to mean False."""
        self.assertIs(as_bool("y"), True)

    def test_an_unrecognised_value_is_refused(self):
        for text in ("maybe", "tru", "yess", "2", "-1", "null", "none", "si"):
            with self.subTest(value=text):
                with self.assertRaises(ValueError):
                    as_bool(text)

    def test_the_refusal_says_what_was_wrong_and_what_is_allowed(self):
        with self.assertRaises(ValueError) as caught:
            as_bool("maybe")
        message = str(caught.exception)
        self.assertIn("maybe", message, "the message must quote the bad value")
        self.assertTrue(
            any(w in message for w in ("true", "yes", "on", "1")),
            f"the message must say what is accepted; got {message!r}",
        )


class BooleanSettingFromEnvironmentTest(unittest.TestCase):
    """The cast is reached through the config layer, so check the whole path:
    a bad boolean must surface as a ConfigError naming the setting."""

    def test_a_bad_boolean_becomes_a_config_error(self):
        from ln3d_pipeline.config.sources import _from_text
        with self.assertRaises(ConfigError) as caught:
            _from_text("maybe", default=True, where="LN3DP_GENERATE_CONFORMERS")
        self.assertIn("LN3DP_GENERATE_CONFORMERS", str(caught.exception))
        self.assertIn("maybe", str(caught.exception))

    def test_a_good_boolean_still_passes_through(self):
        from ln3d_pipeline.config.sources import _from_text
        self.assertIs(_from_text("yes", default=False, where="X"), True)
        self.assertIs(_from_text("off", default=True, where="X"), False)


if __name__ == "__main__":
    unittest.main()
