"""Every reason code must survive its runner's own extraction.

L0 invariant: a runner reports a per-case failure by printing `REASON=CODE`,
and the surrounding shell pulls it back out with `grep -o ... | cut`. If that
extraction cannot express a character the code contains, the code is silently
truncated -- and a truncated code is not a harmless cosmetic loss. It reaches
`retry_policy.decide`, which deliberately raises on an unmapped code rather
than guessing, and that exception kills Stage C and with it the orchestration
of the entire run.

So this is not tested by asserting one known-bad code. It is tested by taking
every code the policy table knows about, pushing it through the real pipeline
lifted out of the real generated runner, and requiring it back unchanged. A
code added later with a character the pattern cannot match fails here, before
it can fail in production.
"""

import re
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.config.retry_policy import REASON_DECISIONS
from ln3d_pipeline.connectors import PREDICTORS


#: The extraction as the runners write it: `grep -o '...' | head -1 | cut -d= -f2`
EXTRACTION = re.compile(r"grep -o '(REASON=[^']*)'([^`\n]*)")


def runners():
    """Yield (backend name, generated single_case.sh text)."""
    for name, predictor in sorted(PREDICTORS.items()):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            farm, out = tmp / "farm", tmp / "out"
            farm.mkdir(parents=True, exist_ok=True)
            try:
                predictor.write_runner(farm, out)
            except Exception:
                # A backend whose runner needs options this test does not
                # supply is out of scope here, not a failure of the invariant.
                continue
            script = farm / "single_case.sh"
            if script.is_file():
                yield name, script.read_text()


class ReasonCodeRoundTripTest(unittest.TestCase):

    def test_at_least_one_runner_extracts_a_reason(self):
        """Guards the test itself: if the runners stop using this shape, the
        round-trip below would vacuously pass."""
        found = [n for n, text in runners() if EXTRACTION.search(text)]
        self.assertTrue(
            found,
            "no generated runner contains a REASON= extraction; this test has "
            "silently stopped testing anything",
        )

    def test_every_known_reason_code_survives_extraction(self):
        for name, text in runners():
            for match in EXTRACTION.finditer(text):
                pattern, tail = match.group(1), match.group(2)
                # Rebuild the runner's own pipeline verbatim.
                pipeline = f"grep -o '{pattern}'{tail}"
                for code in sorted(REASON_DECISIONS):
                    with self.subTest(backend=name, code=code):
                        got = subprocess.run(
                            ["sh", "-c", f'printf "%s\\n" "REASON={code}" | {pipeline}'],
                            capture_output=True, text=True,
                        ).stdout.strip()
                        self.assertEqual(
                            got, code,
                            f"{name}'s runner extracts {got!r} from REASON={code}. "
                            f"A truncated code reaches retry_policy.decide, which "
                            f"raises and takes Stage C down with it.",
                        )

    def test_a_code_with_digits_is_not_truncated(self):
        """The specific shape that was broken: AF2_IMPORT_FAILURE -> AF."""
        self.assertIn("AF2_IMPORT_FAILURE", REASON_DECISIONS)
        for name, text in runners():
            for match in EXTRACTION.finditer(text):
                pipeline = f"grep -o '{match.group(1)}'{match.group(2)}"
                got = subprocess.run(
                    ["sh", "-c",
                     'printf "%s\\n" "REASON=AF2_IMPORT_FAILURE" | ' + pipeline],
                    capture_output=True, text=True,
                ).stdout.strip()
                self.assertEqual(got, "AF2_IMPORT_FAILURE", f"in {name}'s runner")


if __name__ == "__main__":
    unittest.main()
